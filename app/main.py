"""
Chainlit Web UI - DocMind
==================================

启动方式:
    chainlit run main.py -w

主要功能:
1. :func:`on_chat_start` 新会话时建一个"无 KB" Agent, 提示用户上传文档
2. :func:`on_message` 用户消息中携带文件时, 自动重建知识库 + Agent
3. Agent 执行过程以 Chainlit ``Step`` 形式实时展示 (LLM 思考 / 工具调用 / 工具结果)
4. 最终答案通过主 ``Message`` 呈现
5. 多轮对话历史保存在 ``cl.user_session``, 跨轮保持上下文

依据:
- PRD-1.md §5 / §6 (Chainlit 原生展示 Agent 中间步骤)
- IMPLEMENTATION_GUIDE.md 第四阶段
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import chainlit as cl
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# 复用前 3 阶段成果
from core.agent_graph import create_agent_graph
from core.data_loader import SUPPORTED_EXTENSIONS, load_and_split
from core.hybrid_retriever import HybridRetriever, build_hybrid_retriever
# Phase 2 P0 补强: 模型 / 索引缓存池 (单例 + 磁盘缓存)
from core.model_pool import (
    get_embedding,
    get_or_build_index,
    get_reranker,
)

# ============================================================
# 0. 配置加载
# ============================================================
load_dotenv()


# ============================================================
# 1. 工具函数
# ============================================================
async def _build_agent_from_file(file_path: str) -> Tuple[Any, HybridRetriever]:
    """
    从上传文件构建混合检索器, 重新编译 Agent 状态图。

    走 :mod:`model_pool` 快路径:
    1) ``load_and_split`` 切分文档
    2) 按文件 MD5 命中/重建 FAISS 索引 (第二次启动 10x 提速)
    3) 复用单例 Embedding + 单例 Reranker
    4) 内存中秒级重建 BM25

    Parameters
    ----------
    file_path : str
        上传文件在 Chainlit 服务端的本地路径。

    Returns
    -------
    Tuple[CompiledStateGraph, HybridRetriever]
        (已注入新知识库的 Agent 实例, 混合检索器实例)。
        检索器单独返回是为了支持 ``/trace`` 斜杠命令直接调 ``retrieve_with_trace``。
    """
    # 1) 切分
    chunks = load_and_split(file_path=file_path)
    if not chunks:
        raise RuntimeError("文档切分结果为空, 请检查文件内容或格式。")

    # 2) 走 model_pool: 按文件 MD5 命中/重建 FAISS 索引
    cached = get_or_build_index(file_path=file_path, chunks=chunks)

    # 3) 构造混合检索器
    #    - vector_manager: 来自 model_pool (可能复用磁盘缓存)
    #    - reranker:       来自 model_pool 单例 (进程内只 load 一次)
    #    - embedding:      注入到 vector_manager, 也走单例
    retriever = HybridRetriever(
        vector_manager=cached.vector_manager,
        reranker=get_reranker(),
    )
    # build() 会跳过 FAISS 重建 (因为 vector_manager 已有索引), 仅内存级重建 BM25
    retriever.build(documents=cached.chunks)

    # 4) Agent 状态图
    app = create_agent_graph(hybrid_retriever=retriever)
    return app, retriever


def _format_args(args: Dict[str, Any]) -> str:
    """把工具调用参数格式化成单行可读字符串。"""
    parts: List[str] = []
    for k, v in args.items():
        s = str(v)
        if len(s) > 200:
            s = s[:200] + "..."
        parts.append(f"{k}={s!r}")
    return ", ".join(parts) if parts else "(无参数)"


def _format_doc_preview(doc: Document, max_len: int = 120) -> str:
    """把单个 Document 折叠成单行预览。"""
    text = doc.page_content.replace("\n", " ").strip()
    if len(text) > max_len:
        text = text[:max_len] + "..."
    return text


def _format_docs_list(docs: List[Document]) -> str:
    """把 Document 列表格式化为可读的 Markdown 列表。"""
    if not docs:
        return "（无结果）"
    return "\n\n".join(
        f"**[{i}]** {_format_doc_preview(doc)}" for i, doc in enumerate(docs, 1)
    )


def _format_fused_list(fused: List[Tuple[Document, float]]) -> str:
    """RRF 融合结果: 文档 + 融合分数。"""
    if not fused:
        return "（无结果）"
    return "\n\n".join(
        f"**[{i}]** (RRF={score:.4f}) {_format_doc_preview(doc)}"
        for i, (doc, score) in enumerate(fused, 1)
    )


def _format_reranked_list(reranked: List[Tuple[Document, float]]) -> str:
    """Reranker 精排结果: 文档 + 相关度分。"""
    if not reranked:
        return "（无结果）"
    return "\n\n".join(
        f"**[{i}]** (Reranker={score:.4f}) {_format_doc_preview(doc)}"
        for i, (doc, score) in enumerate(reranked, 1)
    )


def _extract_user_text(message: cl.Message) -> str:
    """
    从 Chainlit 用户消息中安全提取纯文本内容。

    兼容性:
    - message.content 是 str (纯文本消息, 最常见)
    - message.content 是 list[dict / TextContentBlock] (多模态消息)

    注意: Chainlit 2.x+ 的用户消息对象**没有** ``output`` 属性, 文本在 ``content`` 里。
    """
    content = getattr(message, "content", None)
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                # 形如 {"type": "text", "text": "..."}
                if "text" in block:
                    parts.append(str(block["text"]))
            elif hasattr(block, "text"):
                parts.append(str(block.text))
        return " ".join(parts).strip()
    return str(content).strip()


# ============================================================
# 1.5 /trace 斜杠命令: 不走 Agent, 直接展示混合检索的 5 段流程
# ============================================================
async def _show_retrieval_trace(query: str, retriever: HybridRetriever) -> None:
    """
    在 Chainlit 中以 5 个可折叠 Step 的形式展示混合检索的完整 trace:
        1) 向量召回 (top_k=10)
        2) BM25 召回 (top_k=10)
        3) RRF 融合 (top 8)
        4) Reranker 精排 (top 3)
        5) 最终返回 (top 3, 高亮)
    """
    trace: Dict[str, Any] = retriever.retrieve_with_trace(query=query)

    # 1) 向量召回
    async with cl.Step(
        name=f"🔍 向量召回 (top {len(trace['vector_hits'])})",
        type="retrieval",
    ) as s:
        s.input = f"query: {query!r}"
        s.output = _format_docs_list(trace["vector_hits"])

    # 2) BM25 召回
    async with cl.Step(
        name=f"🔍 BM25 召回 (top {len(trace['bm25_hits'])})",
        type="retrieval",
    ) as s:
        s.input = f"query: {query!r} (jieba 分词后查询)"
        s.output = _format_docs_list(trace["bm25_hits"])

    # 3) RRF 融合
    async with cl.Step(
        name=f"🔀 RRF 融合 (top {retriever.config.rrf_top_k}, 已按融合分数降序)",
        type="retrieval",
    ) as s:
        s.input = (
            f"合并策略: RRFscore = Σ 1/({retriever.config.rrf_k} + rank), "
            f"双路 (向量 + BM25) 各自贡献"
        )
        s.output = _format_fused_list(trace["rrf_fused"])

    # 4) Reranker 精排
    async with cl.Step(
        name=f"🎯 Cross-Encoder Reranker 精排 (top {retriever.config.rerank_top_n})",
        type="retrieval",
    ) as s:
        s.input = f"模型: {retriever.config.reranker_model}"
        s.output = _format_reranked_list(trace["reranked"])

    # 5) 最终返回 (主消息, 高亮展示)
    final = trace["final"]
    body = (
        f"## ✅ 最终返回 Top-{len(final)}\n\n"
        f"_这部分会作为 ``retrieval_tool`` 的返回值送入 LLM。_\n\n"
        + _format_docs_list(final)
    )
    await cl.Message(content=body).send()


# ============================================================
# 2. Chainlit 事件回调
# ============================================================
@cl.on_chat_start
async def on_chat_start() -> None:
    """
    新会话开始时初始化 Agent 与会话状态。

    注意: 此处先建一个 "无知识库" 的 Agent, 允许用户:
    - 直接体验 calculator 工具
    - 或在下一条消息中上传 PDF/TXT, 触发知识库重建
    """
    if not os.getenv("DEEPSEEK_API_KEY"):
        await cl.Message(
            content=(
                "**[配置错误]** 未检测到 `DEEPSEEK_API_KEY`。\n\n"
                "请在项目根目录的 `.env` 文件中填入真实 Key 后重启服务。"
            )
        ).send()
        return

    # 编译一个"无 KB"的 Agent (retrieval_tool 会自动提示"知识库未构建")
    app = create_agent_graph(hybrid_retriever=None)

    # 初始化会话状态
    cl.user_session.set("app", app)
    cl.user_session.set("retriever", None)  # 上传文档后注入, /trace 命令依赖
    cl.user_session.set("messages", [])  # LangGraph 状态: 累积的 messages
    cl.user_session.set("doc_loaded", False)

    await cl.Message(
        content=(
            "你好, 我是 **DocMind**。\n\n"
            "**使用方式**\n"
            "- 直接发算术题 (如 `1+1等于几?`) → 我会用计算器工具回答。\n"
            "- 想查文档: 点输入框 **附件按钮** 上传一份 PDF / TXT, "
            "我会在下一轮自动建立知识库。\n\n"
            "**调试命令** (上传文档后可用)\n"
            "- ``/trace 你的问题`` → 不走 Agent, 直接展示混合检索的 5 段流程: "
            "向量召回 → BM25 召回 → RRF 融合 → Reranker 精排 → 最终 Top-3。\n"
            "- ``/help`` → 重新显示本说明。\n\n"
            "所有 Agent 的思考 / 工具调用 / 工具结果会在最终答案下方以折叠 Step 形式展示。"
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """
    每收到一条用户消息时触发:
    1. 若消息携带文件 -> 重建知识库 + Agent
    2. 把用户消息追加到会话 history
    3. 以流式 (updates) 方式驱动 Agent, 把每个节点的状态更新渲染为 Chainlit Step
    4. 最终答案发回前端
    """
    app = cl.user_session.get("app")
    history: List[Any] = cl.user_session.get("messages") or []

    # ---------- Step 0: 斜杠命令预处理 (必须在处理文件之前) ----------
    raw_text = _extract_user_text(message)

    # /help: 重新打印欢迎语
    if raw_text in ("/help", "帮助"):
        await cl.Message(
            content=(
                "**使用方式**\n"
                "- 发算术题 → 我用计算器。\n"
                "- 上传 PDF/TXT → 我建知识库后用 RAG 回答。\n\n"
                "**调试命令** (需先上传文档)\n"
                "- ``/trace 你的问题`` → 展示混合检索的 5 段完整流程\n"
                "- ``/help`` → 本说明"
            )
        ).send()
        return

    # /trace <query>: 直接调混合检索器, 展示 trace, 不走 Agent
    if raw_text.startswith("/trace"):
        retriever: HybridRetriever = cl.user_session.get("retriever")
        if retriever is None:
            await cl.Message(
                content="**[trace]** 请先上传一份 PDF / TXT 文档以构建知识库。"
            ).send()
            return
        query = raw_text[len("/trace"):].strip()
        if not query:
            await cl.Message(
                content="**用法**: `/trace 你的问题`  (例: `/trace 休假要提前几天申请?`)"
            ).send()
            return
        await _show_retrieval_trace(query=query, retriever=retriever)
        return

    # ---------- Step 1: 处理上传文件 ----------
    files = [el for el in message.elements or [] if isinstance(el, cl.File)]
    if files:
        # 只取第一个文件 (MVP 单文档)
        file_el: cl.File = files[0]
        file_path: str = file_el.path

        # 后缀校验
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            await cl.Message(
                content=f"**[上传错误]** 不支持的文件类型: `{ext}`, 仅支持 {sorted(SUPPORTED_EXTENSIONS)}。"
            ).send()
            return

        async with cl.Step(name="📄 知识库构建", type="tool") as kb_step:
            kb_step.input = f"文件: {file_el.name} ({ext})"
            try:
                new_app, new_retriever = await _build_agent_from_file(file_path=file_path)
            except Exception as exc:
                kb_step.output = f"❌ 构建失败: {exc}"
                kb_step.is_error = True
                return
            kb_step.output = "✅ 文档切分 + 向量化 + Reranker 索引构建完成。"

        # 用新 Agent + 检索器替换 session 中的值, 并重置 history
        cl.user_session.set("app", new_app)
        cl.user_session.set("retriever", new_retriever)
        cl.user_session.set("messages", [])
        cl.user_session.set("doc_loaded", True)
        app = new_app
        history = []

        await cl.Message(
            content=(
                f"✅ 已成功加载文档 **{file_el.name}**, 可以开始提问了。\n\n"
                f"💡 调试提示: 输入 ``/trace 你想查的问题`` 可直接查看混合检索的 5 段流程 (不走 LLM)。"
            )
        ).send()

    # ---------- Step 2: 文本对话 ----------
    if not raw_text:
        return  # 用户只上传文件但没写问题 -> 等下一轮

    if not app:
        await cl.Message(content="**[内部错误]** Agent 尚未初始化, 请刷新页面重试。").send()
        return

    # 把本轮用户消息追加到 history
    history.append(HumanMessage(content=raw_text))
    cl.user_session.set("messages", history)

    # ---------- Step 3: 流式驱动 Agent ----------
    final_msg = cl.Message(content="")  # 最终答案的承载对象
    await final_msg.send()

    # tool_call_id -> Step 对象的映射, 用于把 ToolMessage 结果回填到对应 Step
    step_by_call_id: Dict[str, cl.Step] = {}

    try:
        # stream_mode="updates": 每个节点执行完都 yield {node_name: state_delta}
        async for chunk in app.astream(
            {"messages": history},
            stream_mode="updates",
        ):
            # chunk 是 dict, 形如 {"agent": {"messages": [AIMessage(...)]}} 或 {"tools": {"messages": [ToolMessage(...)]}}
            for node_name, state_delta in chunk.items():
                new_messages = state_delta.get("messages", [])
                for msg in new_messages:
                    # --- 节点: agent 输出 AIMessage ---
                    if isinstance(msg, AIMessage):
                        # (a) 携带 tool_calls -> LLM 决定要调工具
                        if getattr(msg, "tool_calls", None):
                            # 把"思考"也展示出来 (如果有 content 字段)
                            thought = (msg.content or "").strip()
                            if thought:
                                async with cl.Step(
                                    name="🤔 LLM 思考",
                                    type="llm",
                                ) as think_step:
                                    think_step.input = "上一轮对话 + 工具结果"
                                    think_step.output = thought

                            # 每个 tool_call 一个独立 Step
                            for tc in msg.tool_calls:
                                tc_id = tc.get("id") or ""
                                tc_name = tc.get("name", "unknown_tool")
                                tc_args = tc.get("args", {}) or {}
                                step = cl.Step(
                                    name=f"🔧 调用工具: {tc_name}",
                                    type="tool",
                                )
                                step.input = _format_args(tc_args)
                                await step.send()  # 先发出去, 占位
                                if tc_id:
                                    step_by_call_id[tc_id] = step

                        # (b) 没有 tool_calls -> 最终答案
                        else:
                            content = (msg.content or "").strip()
                            if content:
                                await final_msg.stream_token(content)

                    # --- 节点: tools 输出 ToolMessage (工具执行结果) ---
                    elif isinstance(msg, ToolMessage):
                        tc_id = getattr(msg, "tool_call_id", "") or ""
                        preview = (msg.content or "").strip()
                        # 折叠长结果
                        if len(preview) > 800:
                            preview = preview[:800] + "\n... (已截断)"
                        if tc_id in step_by_call_id:
                            step = step_by_call_id[tc_id]
                            step.output = preview
                            await step.update()
                        else:
                            # 没找到对应 step (少见), 单独展示
                            async with cl.Step(
                                name="🔧 工具结果",
                                type="tool",
                            ) as orphan:
                                orphan.output = preview

                # 直接把本节点新增的消息累加到 history (避免依赖 get_state)
                history.extend(new_messages)
        # ---------- Step 4: 收尾 ----------
        cl.user_session.set("messages", history)
        if not final_msg.content.strip():
            await final_msg.stream_token(
                "_（Agent 没有返回文本内容, 请检查模型配置或重试。）_"
            )
        await final_msg.update()
    except Exception as exc:
        await cl.Message(
            content=f"**[Agent 执行错误]** {exc}\n\n请检查 `DEEPSEEK_API_KEY` / 网络后重试。"
        ).send()


# ============================================================
# 3. (可选) 自定义 Chainlit 头部 - 在 chainlit.md / .chainlit/config.yaml 中也可配置
# ============================================================
