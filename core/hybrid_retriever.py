"""
混合检索 + Reranker 模块
========================

实现 "双路召回 -> RRF 融合 -> Cross-Encoder 精排" 的核心检索链路,
是本项目 PRD 中明确标注的 **核心亮点**。

完整流水线 (依据 IMPLEMENTATION_GUIDE.md 第二阶段):
    1. 向量检索 (FAISS)                              召回 top_k=10
    2. BM25 关键词检索 (rank-bm25 + jieba)            召回 top_k=10
    3. RRF (Reciprocal Rank Fusion) 倒数排名融合     截取 top 8
    4. Cross-Encoder Reranker 精排                    输出 top 3

依据:
- PRD-1.md §5 检索增强 / §6.1 Reranker
- IMPLEMENTATION_GUIDE.md 第二阶段任务与验收标准
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jieba
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

# 复用第一阶段的向量库管理器, 保证 Embedding 模型一致
from .vector_store import VectorStoreManager, build_embedding_model

# ============================================================
# 常量: 严格对齐 PRD §6 / IMPLEMENTATION_GUIDE.md 第二阶段
# ============================================================
DEFAULT_RRF_K: int = 60                  # RRF 公式常数 k, 经典取值
DEFAULT_RETRIEVAL_TOP_K: int = 10        # 单路召回数量 (向量 / BM25 各 10)
DEFAULT_RRF_TOP_K: int = 8               # RRF 融合后送入 Reranker 的数量
DEFAULT_RERANK_TOP_N: int = 3            # Reranker 精排后最终返回数量
DEFAULT_RERANKER_MODEL: str = "BAAI/bge-reranker-base"  # 中文场景使用 BGE Reranker, 替代 PRD 默认的英文 ms-marco
DEFAULT_RERANKER_DEVICE: str = "cpu"     # MVP 阶段统一 CPU; 有 GPU 可改为 "cuda"


# ============================================================
# 工具: 简易中文 / 英文混合分词 (用于 BM25)
# ============================================================
def _tokenize_for_bm25(text: str) -> List[str]:
    """
    针对 BM25 召回的中文 / 英文混合分词器。

    - 中文: 使用 jieba 精确模式
    - 英文 / 数字: 用正则抽取连续字母数字串并统一小写

    这样可以同时照顾纯中文文档、纯英文文档以及中英混排文档。

    Parameters
    ----------
    text : str
        原始文本。

    Returns
    -------
    List[str]
        分词结果列表。
    """
    if not text:
        return []
    # 英文 / 数字: 抽取连续字母数字串并小写
    en_tokens: List[str] = re.findall(r"[A-Za-z0-9]+", text.lower())
    # 中文: jieba 切词并过滤空白
    zh_tokens: List[str] = [tok for tok in jieba.cut(text) if tok.strip()]
    return zh_tokens + en_tokens


# ============================================================
# 配置
# ============================================================
@dataclass
class HybridRetrieverConfig:
    """
    混合检索器配置, 集中管理所有可调参数。

    Attributes
    ----------
    retrieval_top_k : int
        向量路 / BM25 路各自的召回数量。默认 10。
    rrf_top_k : int
        RRF 融合后送入 Reranker 的候选数量。默认 8。
    rerank_top_n : int
        Reranker 精排后最终返回给上层 (LLM) 的片段数。默认 3。
    rrf_k : int
        RRF 公式中的常数 k, 越大则越偏向"靠后名次"的贡献。默认 60。
    reranker_model : str
        Cross-Encoder Reranker 模型 ID。
    reranker_device : str
        Reranker 推理设备, 默认 CPU。
    """

    retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K
    rrf_top_k: int = DEFAULT_RRF_TOP_K
    rerank_top_n: int = DEFAULT_RERANK_TOP_N
    rrf_k: int = DEFAULT_RRF_K
    reranker_model: str = DEFAULT_RERANKER_MODEL
    reranker_device: str = DEFAULT_RERANKER_DEVICE


# ============================================================
# 混合检索器
# ============================================================
class HybridRetriever:
    """
    混合检索器: 向量召回 + BM25 召回 -> RRF 融合 -> Cross-Encoder 精排。

    典型用法:
        >>> retriever = build_hybrid_retriever(documents=chunks)
        >>> top_docs = retriever.retrieve("休假天数")
    """

    def __init__(
        self,
        config: Optional[HybridRetrieverConfig] = None,
        vector_manager: Optional[VectorStoreManager] = None,
        reranker: Optional[CrossEncoder] = None,
    ) -> None:
        """
        Parameters
        ----------
        config : Optional[HybridRetrieverConfig]
            检索器配置, ``None`` 时使用默认参数。
        vector_manager : Optional[VectorStoreManager]
            已构造好的向量库管理器 (便于复用 Embedding)。``None`` 时内部自动创建。
        reranker : Optional[CrossEncoder]
            已加载的 Cross-Encoder 模型, ``None`` 时内部按 ``config.reranker_model`` 加载。
            注意: 首次加载会自动从 HuggingFace 下载模型权重, 需保持网络畅通。
        """
        self.config: HybridRetrieverConfig = config or HybridRetrieverConfig()
        # 向量库管理器 (FAISS 封装)
        self.vector_manager: VectorStoreManager = (
            vector_manager if vector_manager is not None
            else VectorStoreManager(embedding_model=build_embedding_model())
        )
        # BM25 索引 (在 build 时填充)
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_docs: List[Document] = []
        # Cross-Encoder Reranker
        if reranker is not None:
            self.reranker: CrossEncoder = reranker
        else:
            print(
                f"[hybrid_retriever] 正在加载 Reranker: {self.config.reranker_model} "
                f"(device={self.config.reranker_device})..."
            )
            self.reranker = CrossEncoder(
                self.config.reranker_model,
                device=self.config.reranker_device,
            )
            print("[hybrid_retriever] Reranker 加载完成。")

    # ------------------------------------------------------------------
    # 1. 构建索引
    # ------------------------------------------------------------------
    def build(self, documents: List[Document]) -> "HybridRetriever":
        """
        同时构建 FAISS 向量索引与 BM25 倒排索引。

        Parameters
        ----------
        documents : List[Document]
            已切分好的 Document 列表 (来自 :mod:`data_loader`)。

        Returns
        -------
        HybridRetriever
            返回 ``self`` 以支持链式调用。
        """
        if not documents:
            raise ValueError("[hybrid_retriever] 待索引的文档列表不能为空。")

        # 1) FAISS 向量库
        #    若 vector_manager 已构建过索引 (model_pool 快路径), 直接复用, 跳过重建;
        #    否则按常规流程构建。
        if self.vector_manager.vector_store is None:
            self.vector_manager.build(documents=documents)
        else:
            print(
                "[hybrid_retriever] FAISS 复用外部已构建索引 (来自 model_pool 缓存), "
                "跳过重建。"
            )

        # 2) BM25 索引 (内存操作, 总是秒级重建; 与 FAISS 复用兼容)
        tokenized_corpus: List[List[str]] = [
            _tokenize_for_bm25(doc.page_content) for doc in documents
        ]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._bm25_docs = list(documents)
        print(
            f"[hybrid_retriever] BM25 索引构建完成, "
            f"文档数={len(documents)}, 平均词项数="
            f"{sum(len(t) for t in tokenized_corpus) / max(1, len(tokenized_corpus)):.1f}"
        )
        return self

    # ------------------------------------------------------------------
    # 2. 单路召回
    # ------------------------------------------------------------------
    def _vector_search(self, query: str) -> List[Document]:
        """向量路召回: 复用第一阶段 :class:`VectorStoreManager` 的 retrieve 接口。"""
        return self.vector_manager.retrieve(
            query=query,
            top_k=self.config.retrieval_top_k,
        )

    def _bm25_search(self, query: str) -> List[Document]:
        """
        BM25 路召回。

        实现要点:
        - 用 :func:`_tokenize_for_bm25` 对 query 分词
        - 用 ``BM25Okapi.get_scores`` 取得所有文档的 BM25 分
        - 按分数降序截取前 ``retrieval_top_k`` 个, 用 **下标** 映射回 Document
          (避免两个 chunk page_content 重复时丢失信息)
        """
        if self._bm25 is None:
            raise RuntimeError(
                "[hybrid_retriever] BM25 索引未构建, 请先调用 build()。"
            )

        query_tokens: List[str] = _tokenize_for_bm25(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        # 按 BM25 分降序, 截取前 retrieval_top_k 个下标
        ranked_indices: List[int] = sorted(
            range(len(scores)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )[: self.config.retrieval_top_k]

        return [self._bm25_docs[i] for i in ranked_indices]

    # ------------------------------------------------------------------
    # 3. RRF 倒数排名融合
    # ------------------------------------------------------------------
    def _rrf_fuse(
        self,
        ranked_lists: Sequence[List[Document]],
        k: int,
    ) -> List[Tuple[Document, float]]:
        """
        RRF (Reciprocal Rank Fusion) 倒数排名融合。

        公式:
            ``RRFscore(d) = Σ_i  1 / (k + rank_i(d))``

        其中 ``rank_i`` 从 1 开始; 若文档不在某路召回中, 该路贡献为 0。
        k 越大, 不同名次之间的贡献差异越小 (更平滑); 经典值为 60。

        Parameters
        ----------
        ranked_lists : Sequence[List[Document]]
        多路已按相关度排序的文档列表, 例如 ``[vector_hits, bm25_hits]``。
        k : int
        RRF 常数。

        Returns
        -------
        List[Tuple[Document, float]]
        按融合分数从高到低排序的 (Document, 融合分数) 列表。
        """
        scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}
        for ranked in ranked_lists:
            for rank, doc in enumerate(ranked, start=1):
                # 以 page_content 作为去重 key; 若同内容重复, 后者覆盖前者
                key: str = doc.page_content
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
                doc_map[key] = doc

        fused: List[Tuple[str, float]] = sorted(
            scores.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return [(doc_map[key], score) for key, score in fused]

    # ------------------------------------------------------------------
    # 4. Cross-Encoder 精排
    # ------------------------------------------------------------------
    def _rerank(
        self,
        query: str,
        candidates: List[Document],
    ) -> List[Tuple[Document, float]]:
        """
        使用 Cross-Encoder 对 (query, doc) 逐对打分, 按相关度降序返回。

        Parameters
        ----------
        query : str
            用户查询。
        candidates : List[Document]
            RRF 截取后的候选文档列表 (通常 <= rrf_top_k)。

        Returns
        -------
        List[Tuple[Document, float]]
            按 Reranker 打分从高到低排序的 (Document, 相关度分) 列表。
        """
        if not candidates:
            return []
        pairs: List[Tuple[str, str]] = [
            (query, doc.page_content) for doc in candidates
        ]
        scores = self.reranker.predict(pairs, show_progress_bar=False)
        ranked: List[Tuple[Document, float]] = sorted(
            zip(candidates, [float(s) for s in scores]),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked

    # ------------------------------------------------------------------
    # 5. 端到端检索入口
    # ------------------------------------------------------------------
    def retrieve(self, query: str) -> List[Document]:
        """
        端到端混合检索。

        Pipeline:
            vector (top_k=10) + bm25 (top_k=10)
            -> RRF 融合 -> 截取前 8
            -> Cross-Encoder 精排 -> 取前 3

        Parameters
        ----------
        query : str
            用户查询语句。

        Returns
        -------
        List[Document]
            最终精排后的 top_n 个文档片段, 供上层 (Agent) 拼入 Prompt。
        """
        # 双路召回
        vector_hits: List[Document] = self._vector_search(query=query)
        bm25_hits: List[Document] = self._bm25_search(query=query)

        # RRF 融合
        fused: List[Tuple[Document, float]] = self._rrf_fuse(
            ranked_lists=[vector_hits, bm25_hits],
            k=self.config.rrf_k,
        )
        # 截取 top RRF_TOP_K 送入 reranker
        rrf_candidates: List[Document] = [
            doc for doc, _ in fused[: self.config.rrf_top_k]
        ]
        if not rrf_candidates:
            return []

        # Cross-Encoder 精排
        reranked: List[Tuple[Document, float]] = self._rerank(
            query=query,
            candidates=rrf_candidates,
        )
        # 取最终 top N
        final_docs: List[Document] = [
            doc for doc, _ in reranked[: self.config.rerank_top_n]
        ]
        return final_docs

    # ------------------------------------------------------------------
    # 6. 调试 / 验收入口: 返回每一步的中间结果
    # ------------------------------------------------------------------
    def retrieve_with_trace(self, query: str) -> Dict[str, Any]:
        """
        返回包含完整中间步骤的检索轨迹, 便于人工 / 单元测试验收
        "返回的 3 个片段是否最相关"。

        Returns
        -------
        Dict[str, Any]
            包含以下键:
            - query
            - vector_hits          : List[Document]                向量召回 top_k
            - bm25_hits            : List[Document]                BM25 召回 top_k
            - rrf_fused            : List[Tuple[Document, float]]  RRF 融合 top rrf_top_k
            - reranked             : List[Tuple[Document, float]]  Reranker 全量打分
            - final                : List[Document]                最终返回 top_n
        """
        vector_hits: List[Document] = self._vector_search(query=query)
        bm25_hits: List[Document] = self._bm25_search(query=query)
        fused: List[Tuple[Document, float]] = self._rrf_fuse(
            ranked_lists=[vector_hits, bm25_hits],
            k=self.config.rrf_k,
        )
        rrf_candidates: List[Document] = [
            doc for doc, _ in fused[: self.config.rrf_top_k]
        ]
        reranked: List[Tuple[Document, float]] = (
            self._rerank(query=query, candidates=rrf_candidates)
            if rrf_candidates else []
        )
        final_docs: List[Document] = [
            doc for doc, _ in reranked[: self.config.rerank_top_n]
        ]

        return {
            "query": query,
            "vector_hits": vector_hits,
            "bm25_hits": bm25_hits,
            "rrf_fused": fused[: self.config.rrf_top_k],
            "reranked": reranked,
            "final": final_docs,
        }


# ============================================================
# 模块级便捷函数
# ============================================================
def build_hybrid_retriever(
    documents: List[Document],
    config: Optional[HybridRetrieverConfig] = None,
) -> HybridRetriever:
    """
    "从文档列表直接构建混合检索器" 的一站式便捷函数。

    Parameters
    ----------
    documents : List[Document]
        切分后的 Document 列表。
    config : Optional[HybridRetrieverConfig]
        自定义配置, ``None`` 时使用默认。

    Returns
    -------
    HybridRetriever
        已完成构建、可立即调用的检索器实例。
    """
    retriever = HybridRetriever(config=config)
    retriever.build(documents=documents)
    return retriever


# ============================================================
# 本地验收入口:  python hybrid_retriever.py <文档路径> [查询语句]
# ============================================================
if __name__ == "__main__":
    # 让脚本既能作为模块导入, 也能直接 python hybrid_retriever.py 运行
    sys_path = os.path.dirname(os.path.abspath(__file__))
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)

    from data_loader import load_and_split  # noqa: E402  本地导入

    if len(sys.argv) < 2:
        print("用法: python hybrid_retriever.py <文档路径> [查询语句]")
        sys.exit(1)

    file_path: str = sys.argv[1]
    query: str = sys.argv[2] if len(sys.argv) > 2 else "休假天数"

    # 1. 加载 + 切分
    chunks: List[Document] = load_and_split(file_path=file_path)
    print(f"\n[hybrid_retriever] 文档已切分为 {len(chunks)} 个 chunk。")

    # 2. 构建混合检索器 (首次会下载 Embedding / Reranker 权重, 较慢)
    retriever: HybridRetriever = build_hybrid_retriever(documents=chunks)

    # 3. 执行检索 + 输出完整 trace, 方便人工对照每一步
    trace: Dict[str, Any] = retriever.retrieve_with_trace(query=query)

    print("\n" + "=" * 70)
    print(f"查询语句: {trace['query']}")
    print("=" * 70)
    print(f"向量召回: {len(trace['vector_hits'])} 条")
    print(f"BM25 召回: {len(trace['bm25_hits'])} 条")
    print(
        f"RRF 融合 top-{retriever.config.rrf_top_k}: "
        f"{len(trace['rrf_fused'])} 条 (含融合分数)"
    )
    print(
        f"Reranker 精排后取 top-{retriever.config.rerank_top_n}: "
        f"{len(trace['final'])} 条"
    )

    print("\n----- 最终 Top-3 片段预览 -----")
    for i, doc in enumerate(trace["final"], start=1):
        print(f"\n[Final Hit {i}]")
        print(doc.page_content[:300].replace("\n", " "))
        print(f"metadata: {doc.metadata}")
