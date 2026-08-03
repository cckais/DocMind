"""
数据加载与切分模块
==================

本模块负责将用户上传的 PDF / TXT 文档解析为 LangChain 的
:class:`~langchain_core.documents.Document` 对象, 并使用
:class:`~langchain_text_splitters.RecursiveCharacterTextSplitter`
按既定策略 (chunk_size=500, chunk_overlap=50) 进行语义分块,
作为后续向量化的输入。

依据:
- PRD-1.md §5 数据管道 / 向量存储
- IMPLEMENTATION_GUIDE.md 第一阶段: 数据管道 (基础 RAG)
"""
from __future__ import annotations

import os
import sys
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 当前阶段仅支持单文件, 后续如需扩展 (DOCX / MD 等) 在此追加即可
SUPPORTED_EXTENSIONS: set[str] = {".pdf", ".txt"}


def load_document(file_path: str) -> List[Document]:
    """
    根据文件扩展名选择合适的 Loader 加载单份文档。

    Parameters
    ----------
    file_path : str
        待加载文档的绝对或相对路径。

    Returns
    -------
    List[Document]
        LangChain 的 ``Document`` 列表。
        - PDF: 每一页作为一个 Document, ``metadata`` 包含 ``page`` 等字段
        - TXT: 整个文件作为一个 Document

    Raises
    ------
    FileNotFoundError
        当 ``file_path`` 不存在时抛出。
    ValueError
        当文件类型不在 :data:`SUPPORTED_EXTENSIONS` 范围内时抛出。
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"[data_loader] 文件不存在: {file_path}")

    # 提取扩展名 (统一转小写, 兼容 .PDF / .Pdf 之类的大小写)
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()

    if ext == ".pdf":
        # PyPDFLoader 默认按页加载, 利于后续按页定位引用来源
        loader: PyPDFLoader | TextLoader = PyPDFLoader(file_path=file_path)
    elif ext == ".txt":
        # autodetect_encoding=True: 兼容 GBK / UTF-8 等常见编码, 降低出错率
        loader = TextLoader(
            file_path=file_path,
            encoding="utf-8",
            autodetect_encoding=True,
        )
    else:
        raise ValueError(
            f"[data_loader] 不支持的文件类型: {ext}. "
            f"当前仅支持 {sorted(SUPPORTED_EXTENSIONS)}."
        )

    documents: List[Document] = loader.load()
    print(f"[data_loader] 成功加载文件: {file_path} (共 {len(documents)} 个原始片段)")
    return documents


def split_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Document]:
    """
    使用 :class:`RecursiveCharacterTextSplitter` 对 Document 列表进行分块。

    该 Splitter 会按 ``["\\n\\n", "\\n", " ", ""]`` 的优先级递归切分,
    优先保留段落与句子完整性, 避免硬切导致语义断裂。

    Parameters
    ----------
    documents : List[Document]
        来自 :func:`load_document` 的原始 Document 列表。
    chunk_size : int, optional
        每个分块的最大字符数。默认 500 (与 PRD §5 一致)。
    chunk_overlap : int, optional
        相邻分块之间的重叠字符数, 用于在 chunk 之间保留上下文。默认 50。

    Returns
    -------
    List[Document]
        切分后的 Document 列表, 可直接送入向量库构建。
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"[data_loader] chunk_overlap ({chunk_overlap}) 必须小于 "
            f"chunk_size ({chunk_size})."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # length_function 默认使用 len (按字符计数), 中文场景下也基本适用
        # 如需更精确可改用 tiktoken 的 len
    )
    chunks: List[Document] = text_splitter.split_documents(documents)
    print(
        f"[data_loader] 切分完成: {len(documents)} -> {len(chunks)} 个 chunk "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap})"
    )
    return chunks


def load_and_split(
    file_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Document]:
    """
    "加载 + 切分" 的一站式便捷函数, 供上层 (如 :mod:`vector_store`) 直接调用。

    Parameters
    ----------
    file_path : str
        待加载文档路径。
    chunk_size : int, optional
        分块大小。默认 500。
    chunk_overlap : int, optional
        分块重叠大小。默认 50。

    Returns
    -------
    List[Document]
        已切分完毕、可直接用于构建向量库的 Document 列表。
    """
    documents = load_document(file_path=file_path)
    return split_documents(
        documents=documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


# ============================================================
# 本地自测入口:  python data_loader.py <文件路径>
# ============================================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python data_loader.py <文件路径>")
        sys.exit(1)

    sample_path: str = sys.argv[1]
    chunks = load_and_split(file_path=sample_path)

    print(f"\n========== 预览: 第 1 个 Chunk (共 {len(chunks)} 个) ==========")
    if chunks:
        print(chunks[0].page_content[:500])
        print("--- Metadata ---")
        print(chunks[0].metadata)
