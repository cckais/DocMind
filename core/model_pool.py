"""
模型与索引缓存池 (单例 + 磁盘缓存)
====================================

提供 3 类缓存, 让项目"第二次启动 10x 提速":

1. **Embedding 单例** (``get_embedding``)
   - ``BAAI/bge-small-zh-v1.5`` 加载耗时 ~2-3s, 跨调用复用, 进程内只 load 一次。

2. **Reranker 单例** (``get_reranker``)
   - ``BAAI/bge-reranker-base`` 加载耗时 ~5-10s, 跨调用复用, 进程内只 load 一次。

3. **FAISS 索引按文件 MD5 缓存** (``get_or_build_index``)
   - 上传同一份文档时, 跳过 ``切分 -> Embedding -> 构建 FAISS -> 构建 BM25`` 全流程,
     直接 ``load_local`` 已落盘的索引, 提速 10-20x。
   - 缓存目录: ``<项目根>/faiss_index_cache/<md5>/``。

设计原则
--------
- **线程安全**: 用 ``threading.Lock`` 保护单例初始化, 支持 Chainlit 多并发请求。
- **磁盘内容可手工删除**: 缓存目录可随时 ``rm -rf``, 不影响代码正确性。
- **缓存键 = 文件内容 MD5** (而非文件名), 避免改名后命中错误缓存。

依据:
- PRD-1.md §9 变更记录 (V1.1.1) - "FAISS 索引持久化"
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

# 复用现有构造逻辑, 保证 Embedding 配置 (BGE query 指令前缀等) 一致
from .vector_store import (
    DEFAULT_EMBEDDING_MODEL,
    VectorStoreManager,
    build_embedding_model,
)


# ============================================================
# 1. 路径常量
# ============================================================
# 缓存根目录: <项目根>/faiss_index_cache/  (与 chainlit .files/ 同级)
_PROJECT_ROOT: str = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT: str = os.path.join(_PROJECT_ROOT, "faiss_index_cache")
# 单个索引缓存子目录名模板
INDEX_DIR_NAME: str = "index"     # FAISS save_local 的 folder_path
META_FILE_NAME: str = "meta.json"  # 我们自己写的元信息
CHUNKS_FILE_NAME: str = "chunks.json"  # 重建 BM25 用的原始 chunks


# ============================================================
# 2. 单例: Embedding
# ============================================================
_embedding_lock = threading.Lock()
_embedding_instance: Optional[HuggingFaceEmbeddings] = None


def get_embedding() -> HuggingFaceEmbeddings:
    """
    获取 Embedding 模型单例 (线程安全, 懒加载)。

    Returns
    -------
    HuggingFaceEmbeddings
        进程内只 load 一次, 后续调用直接返回缓存实例。
    """
    global _embedding_instance
    # 双重检查锁: 避免每次调用都加锁
    if _embedding_instance is None:
        with _embedding_lock:
            if _embedding_instance is None:
                print(
                    f"[model_pool] 首次加载 Embedding: {DEFAULT_EMBEDDING_MODEL}..."
                )
                _embedding_instance = build_embedding_model()
                print("[model_pool] Embedding 单例已就绪。")
    return _embedding_instance


# ============================================================
# 3. 单例: Reranker
# ============================================================
_reranker_lock = threading.Lock()
_reranker_instance: Optional[CrossEncoder] = None
_reranker_model_id: str = "BAAI/bge-reranker-base"
_reranker_device: str = "cpu"


def get_reranker(
    model_id: str = _reranker_model_id,
    device: str = _reranker_device,
) -> CrossEncoder:
    """
    获取 Cross-Encoder Reranker 单例 (线程安全, 懒加载)。

    Parameters
    ----------
    model_id : str
        Reranker 模型标识。默认 ``BAAI/bge-reranker-base``。
    device : str
        推理设备, 默认 ``"cpu"`` (MVP 阶段); 有 GPU 可传 ``"cuda"``。

    Returns
    -------
    CrossEncoder
        进程内只 load 一次。

    Notes
    -----
    若先后以不同 model_id 调用, **首次调用的 model_id 会被锁定**;
    如需切换模型, 请重启进程。
    """
    global _reranker_instance
    if _reranker_instance is None:
        with _reranker_lock:
            if _reranker_instance is None:
                print(f"[model_pool] 首次加载 Reranker: {model_id} (device={device})...")
                _reranker_instance = CrossEncoder(model_id, device=device)
                print("[model_pool] Reranker 单例已就绪。")
    return _reranker_instance


# ============================================================
# 4. FAISS 索引按文件 MD5 缓存
# ============================================================
@dataclass
class CachedIndex:
    """
    单个文档的完整索引缓存 (含 FAISS + 原始 chunks)。

    Attributes
    ----------
    file_md5 : str
        源文件内容 MD5, 作为缓存键。
    file_path : str
        原始文件路径 (仅用于日志/调试, 不参与缓存命中)。
    num_chunks : int
        切分后的 chunk 数。
    vector_manager : VectorStoreManager
        FAISS 向量库管理器 (可直接 ``.retrieve``)。
    chunks : List[Document]
        原始 chunks, 用于重建 BM25 索引。
    created_at : str
        缓存创建时间 (ISO 格式)。
    """

    file_md5: str
    file_path: str
    num_chunks: int
    vector_manager: VectorStoreManager
    chunks: List[Document]
    created_at: str


# 进程级缓存: md5 -> CachedIndex (避免同进程内重复 load_local)
_memory_cache: Dict[str, CachedIndex] = {}
_memory_cache_lock = threading.Lock()


def _compute_file_md5(file_path: str, chunk_size: int = 1 << 20) -> str:
    """
    计算文件内容的 MD5 (分块读取, 兼容大文件)。

    Parameters
    ----------
    file_path : str
        待计算的文件绝对路径。
    chunk_size : int
        每次读取的字节数, 默认 1MB。

    Returns
    -------
    str
        32 位十六进制 MD5。
    """
    md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            md5.update(block)
    return md5.hexdigest()


def _cache_dir_for(md5: str) -> str:
    """获取指定 md5 的缓存目录绝对路径."""
    return os.path.join(CACHE_ROOT, md5)


def _save_cached_index(
    cache_dir: str,
    file_md5: str,
    file_path: str,
    chunks: List[Document],
    vector_manager: VectorStoreManager,
) -> None:
    """
    把 FAISS 索引 + chunks 落盘到 ``cache_dir``。

    目录结构:
        cache_dir/
        ├── index/
        │   ├── index.faiss    # FAISS 主索引
        │   └── index.pkl      # FAISS docstore
        ├── chunks.json        # 重建 BM25 用
        └── meta.json          # 元信息
    """
    os.makedirs(cache_dir, exist_ok=True)
    faiss_dir = os.path.join(cache_dir, INDEX_DIR_NAME)
    os.makedirs(faiss_dir, exist_ok=True)

    # 1) FAISS 索引 (LangChain save_local)
    vector_manager.save(save_path=faiss_dir)

    # 2) chunks (重建 BM25 需要)
    chunks_payload = [
        {"page_content": d.page_content, "metadata": d.metadata}
        for d in chunks
    ]
    with open(os.path.join(cache_dir, CHUNKS_FILE_NAME), "w", encoding="utf-8") as f:
        json.dump(chunks_payload, f, ensure_ascii=False, indent=2)

    # 3) 元信息
    from datetime import datetime
    meta = {
        "file_md5": file_md5,
        "file_path": file_path,
        "num_chunks": len(chunks),
        "embedding_model": DEFAULT_EMBEDDING_MODEL,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(cache_dir, META_FILE_NAME), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def _load_cached_index(cache_dir: str) -> CachedIndex:
    """
    从 ``cache_dir`` 还原 CachedIndex (FAISS + chunks)。

    Raises
    ------
    FileNotFoundError
        缓存目录不存在或缺少必要文件。
    RuntimeError
        FAISS 加载失败。
    """
    # 1) 读 meta
    meta_path = os.path.join(cache_dir, META_FILE_NAME)
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"缓存元信息缺失: {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 2) 加载 FAISS (复用 VectorStoreManager.load)
    faiss_dir = os.path.join(cache_dir, INDEX_DIR_NAME)
    vector_manager = VectorStoreManager.load(
        load_path=faiss_dir,
        embedding_model=get_embedding(),  # 复用 Embedding 单例
    )

    # 3) 加载 chunks
    chunks_path = os.path.join(cache_dir, CHUNKS_FILE_NAME)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks_payload = json.load(f)
    chunks: List[Document] = [
        Document(page_content=p["page_content"], metadata=p["metadata"])
        for p in chunks_payload
    ]

    return CachedIndex(
        file_md5=meta["file_md5"],
        file_path=meta["file_path"],
        num_chunks=meta["num_chunks"],
        vector_manager=vector_manager,
        chunks=chunks,
        created_at=meta.get("created_at", "unknown"),
    )


def get_or_build_index(
    file_path: str,
    chunks: List[Document],
) -> CachedIndex:
    """
    按文件 MD5 命中或重建索引 (核心快路径)。

    流程:
        1. 计算文件 MD5
        2. 查内存缓存 -> 命中直接返回
        3. 查磁盘缓存 -> 命中: load + 写入内存缓存
        4. 都没命中 -> 构建新索引, save + 写入内存缓存

    Parameters
    ----------
    file_path : str
        文档绝对路径 (用于 MD5 计算, 不直接做缓存键)。
    chunks : List[Document]
        已切分好的 Document 列表。仅在缓存未命中时使用。

    Returns
    -------
    CachedIndex
        永远返回非空; 调用方可直接使用 ``.vector_manager.retrieve(...)``
        和 ``.chunks`` 重建 BM25 索引。
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"[model_pool] 文件不存在: {file_path}")

    # 1) MD5
    file_md5 = _compute_file_md5(file_path)

    # 2) 内存缓存
    with _memory_cache_lock:
        if file_md5 in _memory_cache:
            print(
                f"[model_pool] ⚡ 内存缓存命中: {file_md5[:8]}... "
                f"(chunks={_memory_cache[file_md5].num_chunks})"
            )
            return _memory_cache[file_md5]

    # 3) 磁盘缓存
    cache_dir = _cache_dir_for(file_md5)
    if os.path.isdir(cache_dir) and os.path.exists(
        os.path.join(cache_dir, META_FILE_NAME)
    ):
        print(f"[model_pool] ⚡ 磁盘缓存命中: {cache_dir}")
        cached = _load_cached_index(cache_dir=cache_dir)
        with _memory_cache_lock:
            _memory_cache[file_md5] = cached
        return cached

    # 4) 重建 + 落盘
    print(
        f"[model_pool] 🐢 缓存未命中, 重新构建索引: {file_path} "
        f"(md5={file_md5[:8]}...)"
    )
    vector_manager = VectorStoreManager(embedding_model=get_embedding())
    vector_manager.build(documents=chunks)

    os.makedirs(CACHE_ROOT, exist_ok=True)
    _save_cached_index(
        cache_dir=cache_dir,
        file_md5=file_md5,
        file_path=file_path,
        chunks=chunks,
        vector_manager=vector_manager,
    )
    print(f"[model_pool] ✅ 索引已落盘: {cache_dir}")

    cached = CachedIndex(
        file_md5=file_md5,
        file_path=file_path,
        num_chunks=len(chunks),
        vector_manager=vector_manager,
        chunks=chunks,
        created_at="just now",
    )
    with _memory_cache_lock:
        _memory_cache[file_md5] = cached
    return cached


# ============================================================
# 5. 维护工具
# ============================================================
def clear_cache(md5: Optional[str] = None) -> int:
    """
    清空缓存 (磁盘 + 内存)。

    Parameters
    ----------
    md5 : Optional[str]
        指定要清理的 md5; ``None`` 时清空全部。

    Returns
    -------
    int
        被清理的目录数。
    """
    import shutil
    cleared = 0

    # 内存缓存
    with _memory_cache_lock:
        if md5:
            _memory_cache.pop(md5, None)
        else:
            _memory_cache.clear()

    # 磁盘缓存
    if md5:
        targets = [_cache_dir_for(md5)]
    else:
        targets = (
            [os.path.join(CACHE_ROOT, d) for d in os.listdir(CACHE_ROOT)]
            if os.path.isdir(CACHE_ROOT) else []
        )

    for d in targets:
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
            cleared += 1
    return cleared


def list_cached_indexes() -> List[Dict[str, Any]]:
    """
    列出所有磁盘缓存, 便于排查。

    Returns
    -------
    List[Dict[str, Any]]
        每条包含 file_md5, num_chunks, file_path, created_at, size_mb。
    """
    results: List[Dict[str, Any]] = []
    if not os.path.isdir(CACHE_ROOT):
        return results

    for md5 in os.listdir(CACHE_ROOT):
        meta_path = os.path.join(CACHE_ROOT, md5, META_FILE_NAME)
        if not os.path.exists(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            # 估算占用
            dir_size = 0
            for root, _, files in os.walk(os.path.join(CACHE_ROOT, md5)):
                for name in files:
                    fp = os.path.join(root, name)
                    dir_size += os.path.getsize(fp)
            results.append({
                "file_md5": md5,
                "num_chunks": meta.get("num_chunks", -1),
                "file_path": meta.get("file_path", ""),
                "created_at": meta.get("created_at", ""),
                "size_mb": round(dir_size / 1024 / 1024, 2),
            })
        except Exception:
            continue
    return results


# ============================================================
# 6. 本地自测
# ============================================================
if __name__ == "__main__":
    import sys
    sys_path = os.path.dirname(os.path.abspath(__file__))
    if sys_path not in sys_path:
        sys.path.insert(0, sys_path)
    from data_loader import load_and_split  # noqa: E402

    if len(sys.argv) < 2:
        # 列出已有缓存
        print(f"[model_pool] 缓存根目录: {CACHE_ROOT}")
        items = list_cached_indexes()
        if not items:
            print("[model_pool] 当前没有任何缓存。")
        else:
            print(f"[model_pool] 当前有 {len(items)} 个缓存:\n")
            for it in items:
                print(
                    f"  - {it['file_md5'][:8]}... | "
                    f"{it['num_chunks']} chunks | "
                    f"{it['size_mb']} MB | {it['file_path']}"
                )
        sys.exit(0)

    file_path = sys.argv[1]
    if not os.path.exists(file_path):
        print(f"[model_pool] 文件不存在: {file_path}")
        sys.exit(1)

    # 加载 + 切分
    print(f"[model_pool] 切分文档: {file_path}")
    chunks = load_and_split(file_path=file_path)

    # 触发快路径
    import time
    t0 = time.perf_counter()
    cached = get_or_build_index(file_path=file_path, chunks=chunks)
    elapsed = (time.perf_counter() - t0) * 1000
    print(
        f"\n[model_pool] 完成: md5={cached.file_md5[:8]}... "
        f"chunks={cached.num_chunks} 耗时={elapsed:.1f}ms"
    )

    # 跑一次检索验证
    docs = cached.vector_manager.retrieve(query="休假", top_k=3)
    print(f"\n[model_pool] 验证检索 '休假' -> {len(docs)} 条结果:")
    for i, d in enumerate(docs, 1):
        print(f"  [{i}] {d.page_content[:80]}...")
