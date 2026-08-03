"""
LangGraph 状态图 Agent 模块
===========================

构建基于 :class:`StateGraph` + :class:`ToolNode` 的循环状态机 Agent:

    User Input -> Agent Node (LLM 决策) <-> Tool Node (执行) -> Final Response

工具:
    - retrieval_tool:  封装 :class:`HybridRetriever`, 用于私有知识库问答
    - calculator_tool: 安全四则运算 (仅 +, -, *, /), 基于 ``ast`` 白名单实现

LLM: DeepSeek API (``deepseek-v4-flash``), 通过 OpenAI 兼容协议访问

依据:
- PRD-1.md §6.2 架构流转
- IMPLEMENTATION_GUIDE.md 第三阶段任务与验收标准
- 用户强约束: 必须使用 ``langgraph.StateGraph`` 与 ``ToolNode``,
  严禁使用 ``langchain.agents.initialize_agent`` 与 ``langgraph.prebuilt.create_react_agent``
"""
from __future__ import annotations

import ast
import logging
import operator
import os
from typing import Any, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

# 复用第二阶段成果
from .hybrid_retriever import HybridRetriever


# ============================================================
# 0. 配置加载 (从 .env 读取)
# ============================================================
load_dotenv()

DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_BASE: str = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")
DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")


# ============================================================
# 0.5 LLM 调用重试机制 (Phase 3 P1 补强)
# ============================================================
_logger = logging.getLogger(__name__)

# tenacity 是可选依赖, 没装时自动降级为 noop (不破坏功能)
try:
    from tenacity import (
        before_sleep_log,
        retry,
        retry_if_exception_type,
        stop_after_attempt,
        wait_exponential,
    )
    _HAS_TENACITY = True
except ImportError:  # pragma: no cover
    _HAS_TENACITY = False

# 仅对"可恢复"的 OpenAI / DeepSeek 错误重试:
# - APIConnectionError: 网络断开 / DNS 失败
# - APITimeoutError:    请求超时
# - RateLimitError:     429 限流
# - InternalServerError: 5xx 服务端错误
# **不**重试 BadRequestError (400, 我们的代码错了) / AuthenticationError (401, Key 无效)
try:
    from openai import (
        APIConnectionError,
        APITimeoutError,
        InternalServerError,
        RateLimitError,
    )
    _RETRYABLE_EXCEPTIONS: tuple = (
        APIConnectionError,
        APITimeoutError,
        InternalServerError,
        RateLimitError,
    )
except ImportError:  # pragma: no cover
    # langchain-openai 不同版本可能 import 路径略有差异, 兜底
    _RETRYABLE_EXCEPTIONS = (Exception,)


def _build_retry_decorator():
    """
    根据 tenacity 是否安装, 构造带指数退避的重试装饰器。

    配置:
        - 最多重试 3 次 (共 4 次调用)
        - 指数退避: 1s, 2s, 4s, 最大 10s
        - 仅对 ``_RETRYABLE_EXCEPTIONS`` 触发
        - 重试前 WARNING 日志, 含异常类型与重试次数
    """
    if not _HAS_TENACITY:
        # 没装 tenacity, 返回 noop 装饰器
        def _noop(fn):
            _logger.warning(
                "[agent_graph] tenacity 未安装, LLM 调用无重试保护。"
                "建议 ``pip install tenacity``。"
            )
            return fn
        return _noop

    return retry(
        retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        before_sleep=before_sleep_log(_logger, logging.WARNING),
        reraise=True,
    )


# 进程级单例, 避免每次构建 Agent 都重新包装
_llm_retry_decorator = _build_retry_decorator()


@_llm_retry_decorator
def _invoke_llm_with_retry(llm: Any, messages: List[Any]) -> Any:
    """
    带重试的 LLM 调用。

    包装 ``llm.invoke(messages)``, 在网络/超时/限流/5xx 时自动指数退避重试 3 次。
    鉴权 / 参数错误等"不可恢复"错误会立即抛出, 不浪费重试次数。
    """
    return llm.invoke(messages)


# ============================================================
# 1. 安全计算器 (基于 ast 解析, 严格白名单, 绝不使用 eval)
# ============================================================
# 仅允许这些二元/一元运算符, 其它一切 (函数调用、属性访问、指数、求余...) 一律拒绝
_ALLOWED_BIN_OPS: dict = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_ALLOWED_UNARY_OPS: dict = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_node(node: ast.AST) -> float:
    """
    递归计算 AST 节点, 仅支持数字常量与四则运算符。
    任何不在白名单内的节点 (函数调用、Name、Attribute 等) 直接抛错。
    """
    # 数字字面量
    if isinstance(node, ast.Constant):
        # 显式拒绝 bool (True == 1, 不希望 1 + True 这种语义混淆)
        if isinstance(node.value, bool):
            raise ValueError("不支持布尔值参与计算")
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"不支持的常量类型: {type(node.value).__name__}")
        return float(node.value)

    # 二元运算: a + b, a - b, a * b, a / b
    if isinstance(node, ast.BinOp):
        op = _ALLOWED_BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的二元运算符: {type(node.op).__name__}")
        return op(_safe_eval_node(node.left), _safe_eval_node(node.right))

    # 一元运算: +a, -a
    if isinstance(node, ast.UnaryOp):
        op = _ALLOWED_UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的一元运算符: {type(node.op).__name__}")
        return op(_safe_eval_node(node.operand))

    # 其它任何节点 (Call / Name / Subscript / Compare ...) 全部拒绝
    raise ValueError(f"不支持的表达式节点: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    """
    安全计算四则运算表达式。仅支持 ``+ - * /``、括号、正负号、整数与浮点数。

    Parameters
    ----------
    expression : str
        形如 ``"(5+4)*2"``、``"-3.14*2"`` 的表达式。

    Returns
    -------
    float
        计算结果。

    Raises
    ------
    ValueError
        表达式为空或包含非法字符。
    ZeroDivisionError
        除数为零。
    SyntaxError
        表达式语法不合法。
    """
    if not expression or not expression.strip():
        raise ValueError("表达式为空")
    tree = ast.parse(expression.strip(), mode="eval")
    return _safe_eval_node(tree.body)


# ============================================================
# 2. 工具定义
# ============================================================
def _make_retrieval_tool(
    hybrid_retriever: Optional[HybridRetriever],
) -> BaseTool:
    """
    闭包工厂: 把 :class:`HybridRetriever` 实例绑定到 ``retrieval_tool`` 的实现里。

    用闭包 + ``@tool`` 而不是显式继承 ``BaseTool`` 是为了:
    1. 让 LangChain 自动从签名/类型注解推断 args_schema (Pydantic)
    2. 让 LLM 通过工具描述准确理解何时调用
    """

    @tool
    def retrieval_tool(query: str) -> str:
        """
        从私有知识库中检索与 ``query`` 最相关的 3 条文档片段。

        何时调用:
            - 用户询问具体业务规则、制度、操作流程、定义等"需要查文档"的问题。

        输入:
            - query: 用户问题的核心问句或关键词 (直接传中文原句即可)。

        输出:
            - 按相关度排序的文档片段, 用 ``---`` 分隔, 每个片段以 ``[片段 N]`` 开头;
            - 若未命中, 返回 ``"知识库中未找到与该问题相关的内容"``。
        """
        if hybrid_retriever is None:
            return "[retrieval_tool] 错误: 知识库尚未构建, 请先加载文档。"
        try:
            docs = hybrid_retriever.retrieve(query=query)
        except Exception as exc:  # 兜底, 避免单次工具异常击穿整个 Agent
            return f"[retrieval_tool] 错误: 检索失败 - {exc}"
        if not docs:
            return "[retrieval_tool] 知识库中未找到与该问题相关的内容。"
        return "\n\n---\n\n".join(
            f"[片段 {i + 1}]\n{doc.page_content}" for i, doc in enumerate(docs)
        )

    return retrieval_tool


@tool
def calculator_tool(expression: str) -> str:
    """
    四则运算计算器。仅支持 ``+ - * /``、括号、正负号、整数与浮点数。

    何时调用:
        - 用户问题涉及具体数值推演 (例如 "5+4*2 是多少?") 时。
        - **必须** 通过本工具计算, 不要在脑子里心算。

    输入:
        - expression: 数学表达式字符串, 例如 ``"(5+4)*2"``、``"100/4"``。

    输出:
        - 数值结果 (字符串形式); 若表达式非法会返回错误说明, 不会抛异常。
    """
    try:
        result = safe_calculate(expression)
        # 整数结果去掉无意义的 .0
        if result.is_integer():
            return str(int(result))
        return str(result)
    except ZeroDivisionError:
        return "[calculator_tool] 错误: 除数不能为零。"
    except SyntaxError:
        return f"[calculator_tool] 错误: '{expression}' 不是合法的数学表达式。"
    except ValueError as exc:
        return f"[calculator_tool] 错误: {exc}"
    except Exception as exc:
        return f"[calculator_tool] 错误: 计算失败 - {exc}"


# ============================================================
# 3. Agent 状态与 System Prompt
# ============================================================
# 直接复用 LangGraph 预置的 MessagesState (内部已配 add_messages reducer)
AgentState = MessagesState


SYSTEM_PROMPT: str = """你是一个企业内部的智能文档问答助手, 名字叫 DocMind。

## 你可以使用的工具
1. retrieval_tool
   - 当用户询问具体业务规则、制度、操作流程、定义等"需要查文档"的问题时调用。
   - 输入应直接传用户的中文原句。
2. calculator_tool
   - 当问题涉及数值推演 (加减乘除) 时调用。
   - **必须** 通过本工具完成计算, 不要在脑子里心算。

## 回答规则
- **严格基于工具返回的内容作答**, 严禁编造文档里没有的规则、数字或日期。
- 若 retrieval_tool 返回"未找到"或知识库尚未构建, 必须明确回复
  "知识库中未找到相关信息, 请补充资料", **绝对不能瞎编**。
- 若同一个问题既需要查文档又需要计算, 请按顺序调用:
  先 retrieval_tool 取规则, 再 calculator_tool 算结果, 最后综合两者给出答案。
- 回答简洁清晰, 必要时用列表 / 分点呈现。
- 不要主动提及工具名或内部实现细节, 用自然语言回答用户。
"""


# ============================================================
# 4. Agent State Graph 构建
# ============================================================
def create_agent_graph(
    hybrid_retriever: Optional[HybridRetriever] = None,
    model: str = DEEPSEEK_MODEL,
    api_key: str = DEEPSEEK_API_KEY,
    api_base: str = DEEPSEEK_API_BASE,
    temperature: float = 0.0,
) -> Any:
    """
    构造并编译 LangGraph Agent 状态图。

    Parameters
    ----------
    hybrid_retriever : Optional[HybridRetriever]
        已经 ``build`` 好的混合检索器, 用于 ``retrieval_tool``。
        ``None`` 时该工具会返回"知识库未构建"的提示 (仍能跑, 只是答不了文档问题)。
    model : str
        DeepSeek 模型名, 默认从环境变量 ``DEEPSEEK_MODEL`` 读取, 缺省 ``deepseek-v4-flash``。
    api_key : str
        DeepSeek API Key, 默认从环境变量 ``DEEPSEEK_API_KEY`` 读取。
    api_base : str
        DeepSeek API base URL, 默认从环境变量 ``DEEPSEEK_API_BASE`` 读取。
    temperature : float
        LLM 采样温度。``0`` 表示更确定性的输出 (推荐用于工具调用场景)。

    Returns
    -------
    CompiledStateGraph
        编译后的可执行 Agent, 直接 ``app.invoke({"messages": [...]})`` 即可。

    Raises
    ------
    ValueError
        当 ``api_key`` 为空时抛出。
    """
    if not api_key:
        raise ValueError(
            "[agent_graph] DEEPSEEK_API_KEY 未配置, 请在 .env 中设置后重试。"
        )

    # 1) 工具列表
    tools: List[BaseTool] = [
        _make_retrieval_tool(hybrid_retriever),
        calculator_tool,
    ]

    # 2) LLM (DeepSeek 兼容 OpenAI 协议, 直接复用 langchain-openai 的 ChatOpenAI)
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=api_base,
        temperature=temperature,
    )
    llm_with_tools = llm.bind_tools(tools)

    # 3) 节点定义 ---------------------------------------------------------
    def agent_node(state: AgentState) -> dict:
        """
        Agent 决策节点。

        每次 LLM 调用前都把 SystemMessage 拼在最前面, 但 **不写入 state**,
        避免污染历史消息 (history 只保留真实的多轮对话)。

        LLM 调用走 :func:`_invoke_llm_with_retry`,
        遇到网络抖动/超时/限流/服务端错误时自动指数退避重试 3 次。
        """
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"])
        response = _invoke_llm_with_retry(llm_with_tools, messages)
        return {"messages": [response]}

    # LangGraph 官方 ToolNode: 自动读取最后一条 AIMessage 的 tool_calls,
    # 依次执行, 并把结果封装成 ToolMessage 写回 state["messages"]
    tool_node = ToolNode(tools=tools)

    def should_continue(state: AgentState) -> str:
        """
        条件边路由:
        - 若最后一条 AIMessage 携带非空 ``tool_calls`` -> 跳到 ``tools`` 节点;
        - 否则视为 LLM 已给出最终答案 -> 返回 END 终止流程。
        """
        last_message = state["messages"][-1]
        # tool_calls 是 list[ToolCall], 非空才视为"想调工具"
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END

    # 4) 构建图 -----------------------------------------------------------
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)

    # 入口
    workflow.add_edge(START, "agent")

    # 条件边: agent 决策后, 选 tools / END
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END,
        },
    )

    # 工具执行完 -> 回到 agent 继续思考 / 总结 (形成循环)
    workflow.add_edge("tools", "agent")

    return workflow.compile()


# ============================================================
# 5. 本地验收入口
# ============================================================
if __name__ == "__main__":
    import sys
    sys_path = os.path.dirname(os.path.abspath(__file__))
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)

    from data_loader import load_and_split  # noqa: E402
    from hybrid_retriever import build_hybrid_retriever  # noqa: E402

    if len(sys.argv) < 2:
        print("用法:")
        print("  python -m core.agent_graph <文档路径>              # 自动跑 4 个验收 case")
        print("  python -m core.agent_graph <文档路径> --chat      # 进入命令行交互模式")
        sys.exit(1)

    file_path: str = sys.argv[1]
    chat_mode: bool = "--chat" in sys.argv

    # 1. 加载 + 切分
    print(f"[agent_graph] 正在加载并切分文档: {file_path}")
    chunks = load_and_split(file_path=file_path)
    print(f"[agent_graph] 切分完成, 共 {len(chunks)} 个 chunk。")

    # 2. 构建混合检索器 (首次会下载 Embedding + Reranker, 需保证 HF_ENDPOINT 已设)
    retriever = build_hybrid_retriever(documents=chunks)
    print("[agent_graph] 混合检索器构建完成。\n")

    # 3. 构建 Agent
    app = create_agent_graph(hybrid_retriever=retriever)
    print("[agent_graph] Agent Graph 编译完成。\n")

    # 4. 验收 -------------------------------------------------------------
    test_queries: List[str] = [
        "1+1等于几?",                                              # -> calculator
        "休假要提前几天申请?",                                     # -> retrieval
        "如果我有5天年假, 连上前后的周末, 总共能休息多少天?",       # -> retrieval + calculator
        "今天天气怎么样?",                                         # -> 拒答 (retrieval 返回空)
    ]

    if chat_mode:
        print("=" * 60)
        print("进入命令行交互模式 (输入 'quit' / 'exit' / 'q' 退出)")
        print("=" * 60)
        history: list = []
        while True:
            try:
                user_input = input("\nUser: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not user_input or user_input.lower() in ("quit", "exit", "q"):
                print("Bye!")
                break
            history.append(HumanMessage(content=user_input))
            result = app.invoke({"messages": history})
            history = result["messages"]  # 关键: 把完整 state (含 tool 消息) 喂给下一轮
            final = history[-1]
            print(f"Assistant: {final.content}")
    else:
        print("=" * 60)
        print("自动验收 (4 个 case, 打印完整 Agent 轨迹)")
        print("=" * 60)
        for q in test_queries:
            print(f"\n>>> User: {q}")
            result = app.invoke({"messages": [HumanMessage(content=q)]})
            msgs = result["messages"]
            # 打印中间过程, 方便观察 Agent 决策 (tool calls / observations)
            for m in msgs[1:]:  # 跳过原始 HumanMessage
                kind = type(m).__name__
                if kind == "AIMessage":
                    if getattr(m, "tool_calls", None):
                        for tc in m.tool_calls:
                            print(f"   [Thought->Action] {tc['name']}({tc['args']})")
                    else:
                        content = (m.content or "").strip()
                        print(f"   [Final Answer] {content}")
                elif kind == "ToolMessage":
                    preview = (m.content or "").replace("\n", " ")
                    if len(preview) > 200:
                        preview = preview[:200] + "..."
                    print(f"   [Observation] {preview}")
            print("-" * 60)
