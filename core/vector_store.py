"""
向量存储与基础检索模块
======================

封装基于 FAISS 的本地向量库构建、持久化以及基础相似度检索。
Embedding 模型使用 :mod:`sentence-transformers` 提供的
``all-MiniLM-L6-v2`` (轻量、CPU 友好, 满足 MVP 阶段需求)。

依据:
- PRD-1.md §5 / §6.1 (Embedding: sentence-transformers, Vector DB: FAISS)
- IMPLEMENTATION_GUIDE.md 第一阶段任务: "将分块存入 FAISS, 实现 retrieve(query, top_k=10)"

第二阶段会在此模块之上叠加 BM25 + Reranker 形成混合检索,
因此本模块只负责"纯向量召回"这一最底层的能力, 保持职责单一。
"""
from __future__ import annotations

import os
from typing import Any, List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# PRD 默认模型为英文 all-MiniLM-L6-v2, 不适合中文场景。
# 中文项目改用 BAAI 的 BGE 系列 (智源开源), 兼顾质量与 CPU 速度。
DEFAULT_EMBEDDING_MODEL: str = "BAAI/bge-small-zh-v1.5"

# BGE 中文 Embedding 的 query 检索指令前缀 (官方强烈推荐加上, 否则召回质量明显下降)
_BGE_ZH_QUERY_INSTRUCTION: str = "为这个句子生成表示以用于检索相关文章："


class _BGEZhQueryEmbeddings(HuggingFaceEmbeddings):
    """
    BGE 中文 Embedding 的轻量包装。

    - 仅在 ``embed_query`` 时拼接检索指令前缀, 文档侧 ``embed_documents`` 保持原样
    - 对调用方完全透明, 任何 LangChain ``VectorStore`` 都可直接消费
    """

    def __init__(self, query_instruction: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._query_instruction: str = query_instruction

    def embed_query(self, text: str) -> List[float]:
        return super().embed_query(self._query_instruction + text)


def build_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    cache_folder: Optional[str] = None,
    device: str = "cpu",
) -> HuggingFaceEmbeddings:
    """
    构造一个 LangChain 兼容的 Embedding 模型实例。

    Parameters
    ----------
    model_name : str
        HuggingFace 上的模型标识。默认 ``BAAI/bge-small-zh-v1.5`` (中文友好)。
    cache_folder : Optional[str]
        模型缓存目录, ``None`` 时使用 HuggingFace 默认路径
        (可通过环境变量 ``HF_HOME`` 调整)。
    device : str
        推理设备, MVP 阶段统一使用 ``"cpu"``。如有 GPU 可改为 ``"cuda"``。

    Returns
    -------
    HuggingFaceEmbeddings
        可被 LangChain ``VectorStore`` 直接消费的 Embeddings 实例。
        当 ``model_name`` 同时包含 ``bge`` 与 ``zh`` 时, 自动为 query 拼检索指令前缀。
    """
    # normalize_embeddings=True: 输出 L2 归一化向量,
    # 使 FAISS 内积距离等价于余弦相似度, 检索质量更稳定
    encode_kwargs: dict = {"normalize_embeddings": True}
    model_kwargs: dict = {"device": device}
    if cache_folder:
        model_kwargs["cache_folder"] = cache_folder

    common_kwargs: dict = {
        "model_name": model_name,
        "model_kwargs": model_kwargs,
        "encode_kwargs": encode_kwargs,
    }
    # 仅当使用 BGE 中文系列时, 自动启用 query 检索指令前缀
    is_bge_zh: bool = "bge" in model_name.lower() and "zh" in model_name.lower()
    if is_bge_zh:
        return _BGEZhQueryEmbeddings(
            query_instruction=_BGE_ZH_QUERY_INSTRUCTION,
            **common_kwargs,
        )
    return HuggingFaceEmbeddings(**common_kwargs)


class VectorStoreManager:
    """
    FAISS 向量库管理器。

    将 Embedding 模型与 FAISS 索引封装在一起, 对外暴露
    **构建 / 保存 / 加载 / 检索** 四个核心能力。
    第二阶段的混合检索将以本类的 :meth:`retrieve` 为基础进行扩展。
    """

    def __init__(
        self,
        embedding_model: Optional[HuggingFaceEmbeddings] = None,
        vector_store: Optional[FAISS] = None,
    ) -> None:
        """
        Parameters
        ----------
        embedding_model : Optional[HuggingFaceEmbeddings]
            自定义 Embedding 模型, ``None`` 时使用 :func:`build_embedding_model` 默认构造。
        vector_store : Optional[FAISS]
            已构建好的 FAISS 索引, 通常由 :meth:`load` 注入。
        """
        self.embedding_model: HuggingFaceEmbeddings = (
            embedding_model if embedding_model is not None else build_embedding_model()
        )
        self.vector_store: Optional[FAISS] = vector_store

    # ------------------------------------------------------------------
    # 1. 构建
    # ------------------------------------------------------------------
    def build(self, documents: List[Document]) -> "VectorStoreManager":
        """
        从 Document 列表构建 FAISS 索引。

        Parameters
        ----------
        documents : List[Document]
            来自 :mod:`data_loader` 切分后的文档片段。

        Returns
        -------
        VectorStoreManager
            返回 ``self`` 以支持链式调用 (例如 ``manager.build(...).save(...)``)。

        Raises
        ------
        ValueError
            当 ``documents`` 为空时抛出。
        """
        if not documents:
            raise ValueError("[vector_store] 构建向量库的文档列表不能为空。")

        self.vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embedding_model,
        )
        print(
            f"[vector_store] FAISS 索引构建完成, 共索引 {len(documents)} 个 chunk。"
        )
        return self

    # ------------------------------------------------------------------
    # 2. 持久化
    # ------------------------------------------------------------------
    def save(self, save_path: str) -> None:
        """
        将 FAISS 索引持久化到本地目录。

        Parameters
        ----------
        save_path : str
            目标目录路径, 不存在时自动创建。

        Raises
        ------
        RuntimeError
            当尚未调用 :meth:`build` 时抛出。
        """
        if self.vector_store is None:
            raise RuntimeError(
                "[vector_store] 向量库尚未构建, 请先调用 build() 再保存。"
            )

        os.makedirs(save_path, exist_ok=True)
        # 新版 LangChain 的 save_local 出于安全考虑, 反序列化时需显式 allow_dangerous_deserialization=True
        self.vector_store.save_local(folder_path=save_path)
        print(f"[vector_store] FAISS 索引已保存至: {save_path}")

    @classmethod
    def load(
        cls,
        load_path: str,
        embedding_model: Optional[HuggingFaceEmbeddings] = None,
    ) -> "VectorStoreManager":
        """
        从本地目录加载已构建好的 FAISS 索引。

        Parameters
        ----------
        load_path : str
            之前 :meth:`save` 时使用的目录。
        embedding_model : Optional[HuggingFaceEmbeddings]
            用于反序列化的 Embedding 模型。**必须与构建时一致**, 否则向量空间不匹配。

        Returns
        -------
        VectorStoreManager
            加载完成的检索器实例。
        """
        if not os.path.isdir(load_path):
            raise FileNotFoundError(
                f"[vector_store] 索引目录不存在: {load_path}, 请先 build/save。"
            )

        embedding_model = (
            embedding_model if embedding_model is not None else build_embedding_model()
        )
        vector_store = FAISS.load_local(
            folder_path=load_path,
            embeddings=embedding_model,
            allow_dangerous_deserialization=True,
        )
        manager = cls(embedding_model=embedding_model, vector_store=vector_store)
        print(f"[vector_store] FAISS 索引已从 {load_path} 加载完成。")
        return manager

    # ------------------------------------------------------------------
    # 3. 检索
    # ------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = 10) -> List[Document]:
        """
        基于向量相似度检索最相关的 ``top_k`` 个文档片段。

        Parameters
        ----------
        query : str
            用户查询文本。
        top_k : int, optional
            返回的最大片段数。默认 10 (与 IMPLEMENTATION_GUIDE.md 第一阶段一致)。

        Returns
        -------
        List[Document]
            按相似度从高到低排序的 Document 列表, ``metadata`` 中保留原始来源信息。

        Raises
        ------
        RuntimeError
            当尚未构建或加载索引时抛出。
        """
        if self.vector_store is None:
            raise RuntimeError(
                "[vector_store] 向量库尚未构建或加载, 请先调用 build() 或 load()."
            )
        if top_k <= 0:
            raise ValueError(f"[vector_store] top_k 必须为正整数, 当前为 {top_k}.")

        results: List[Document] = self.vector_store.similarity_search(
            query=query,
            k=top_k,
        )
        return results


# ----------------------------------------------------------------------
# 模块级便捷函数: 供脚本或上层直接调用
# ----------------------------------------------------------------------
def build_retriever_from_documents(
    documents: List[Document],
    embedding_model: Optional[HuggingFaceEmbeddings] = None,
) -> VectorStoreManager:
    """
    "从文档列表直接构建检索器" 的一站式便捷函数。

    Parameters
    ----------
    documents : List[Document]
        已切分好的 Document 列表。
    embedding_model : Optional[HuggingFaceEmbeddings]
        自定义 Embedding 模型。

    Returns
    -------
    VectorStoreManager
        已完成构建、可以立即调用的检索器实例。
    """
    manager = VectorStoreManager(embedding_model=embedding_model)
    manager.build(documents=documents)
    return manager


# ============================================================
# 本地自测入口:  python vector_store.py <文档路径> [查询语句]
# ============================================================
if __name__ == "__main__":
    # 将同级目录加入 sys.path, 便于 python vector_store.py 直接运行
    sys_path = os.path.dirname(os.path.abspath(__file__))
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)

    from data_loader import load_and_split  # noqa: E402  本地导入, 避免在作为模块导入时报错

    if len(sys.argv) < 2:
        print("用法: python vector_store.py <文档路径> [查询语句]")
        sys.exit(1)

    file_path: str = sys.argv[1]
    query: str = sys.argv[2] if len(sys.argv) > 2 else "这份文档讲了什么？"

    # 1. 加载并切分
    chunks = load_and_split(file_path=file_path)

    # 2. 构建向量库
    retriever = build_retriever_from_documents(documents=chunks)

    # 3. 执行检索
    results = retriever.retrieve(query=query, top_k=10)
    print(f"\n========== 查询: {query!r} ==========")
    print(f"命中 {len(results)} 条结果, 预览 Top-3:\n")
    for i, doc in enumerate(results[:3], start=1):
        print(f"--- Hit {i} ---")
        print(doc.page_content[:300].replace("\n", " "))
        print(f"metadata: {doc.metadata}\n")
