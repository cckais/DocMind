# DocMind (智心文档) 开发实施与测试指南

这份文档是从早期草案中提取的开发实操指南，非常适合用于指导 AI (Vibe Coding) 进行分阶段开发和测试验证。

## 1. 开发阶段与 Vibe Coding 指令拆分（按此顺序喂给 AI）

### 第一阶段：数据管道（基础 RAG）
- **任务**：写 `data_loader.py`，读取 PDF，用 `RecursiveCharacterTextSplitter` 分块（chunk_size=500, overlap=50）。
- **任务**：写 `vector_store.py`，将分块存入 FAISS，并实现 `retrieve(query, top_k=10)`。

### 第二阶段：进阶检索（混合 + 重排）—— **核心亮点**
- **任务**：写 `hybrid_retriever.py`。
    - 执行向量检索召回 10 条。
    - 执行 BM25 检索召回 10 条。
    - 用 RRF（倒数排名融合）合并排序。
    - 取前 8 条送入 Cross-Encoder Reranker，输出最终精排 Top-3。
- **验收**：单独运行脚本，输入“休假天数”，看返回的 3 个片段是否最相关。

### 第三阶段：封装为 Agent 工具（LangChain/LangGraph）
- **任务**：写 `agent_graph.py`。
    - 将上面的 `hybrid_retriever` 封装为 `retrieval_tool`。
    - 内置一个 `calculator_tool`（仅处理四则运算）。
    - 使用 **LangGraph** 构建 `Agent State Graph`：包含 `Agent Node`（决策） -> `Tools Node`（执行） -> 循环返回。
- **验收**：输入“1+1等于几？”看是否调用计算器；输入“休假要提前几天申请？”看是否调用 RAG 工具。

### 第四阶段：交互与可观测性（测试体验）
- **任务**：写 `main.py`。
    - 启动命令行循环。
    - 开启 LangChain 的 `debug=True` 或 `langsmith`（可选），打印每次 Agent 的 `intermediate_steps`，让你看到“Thought/Action/Observation”过程。

---

## 2. 测试体验过程（验收标准清单）

要体验“落地和测试过程”，你需要按以下清单执行，并记录结果：

1.  **单元测试（离线评估）**：
    - 准备一个包含 5 个 Q&A 的 `test_queries.json`（根据你的 PDF 人工标注）。
    - 写一个 `evaluate.py`，只运行 **第二阶段** 的检索器，计算 `Hit Rate@3`（即正确答案是否出现在 Rerank 后的前 3 条中）。
    - *预期体验*：你会看到混合检索+重排的 Hit Rate 显著高于纯向量检索。

2.  **集成测试（Agent 轨迹测试）**：
    - 输入：“帮我算一下，如果我有5天年假，连上前后的周末，总共能休息多少天？”
    - *检查点*：Agent 必须调用 `calculator` 工具完成 `5+4=9`，而不是让 LLM 直接猜答案。

3.  **鲁棒性测试（拒答测试）**：
    - 输入：“今天天气怎么样？”（文档里没有）。
    - *检查点*：RAG 工具返回空或低分，Agent 应明确回复“资料库中无相关信息，请补充”，**绝对不能瞎编**。

---

## 3. 非功能需求（防坑指南）
- **速度**：本地 Reranker 可能较慢（CPU），可在 `retriever` 中设置 `top_k` 为较小值（如 8）以提升速度。
- **Token 消耗**：Agent 的 Prompt 要写清楚，限制传入 RAG 工具的 Context 长度（只传精排后的 Top-3，且总字数小于 2000 字）。

---

### 💡 Vibe Coding 实操建议
当你把上述“第三阶段”的提示词喂给 AI 时，一定要加上这句话约束它：
> “请使用 `langgraph` 的 `ToolNode` 和 `StateGraph` 实现，并且把 `RETRIEVE` 和 `CALCULATE` 定义为独立的工具节点，不要用老旧的 `initialize_agent`。”

完成这个 MVP 后，你就可以体会出：“**自主实现混合检索 RAG 流水线，并基于 LangGraph 构建多工具 Agent，通过离线 Hit Rate 评估与在线轨迹测试验证系统有效性。**”