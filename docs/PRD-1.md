# 项目 PRD：DocMind (智心文档)

## 1. 文档概述
| 属性 | 内容 |
| :--- | :--- |
| **文档版本** | V1.1 (MVP Web 版) |
| **项目名称** | DocMind (智心文档) |
| **项目状态** | 需求评审阶段 |
| **核心技术** | LangChain, LangGraph, RAG, Chainlit, DeepSeek |

## 2. 项目背景与目标
### 2.1 项目背景
当前企业内部存在大量规章制度、操作手册等非结构化文档，员工获取信息效率低下，往往需要耗费大量时间阅读或向特定人员询问。传统的关键字搜索无法理解用户意图，且无法进行逻辑推理和综合总结。

### 2.2 项目目标 (MVP 阶段)
- **快速验证核心假设**：基于 LangChain + RAG 架构的智能体系统能否有效提升私有知识检索与问答的准确率。
- **构建最小可行性产品**：提供一个稳定、可扩展的基于 Web 的可视化交互界面，实现基于单文档的高质量问答及多工具智能路由调用。

## 3. 核心用户与场景
- **目标用户**：企业内部员工。
- **典型场景**：
  - **知识问答**：员工上传《公司休假制度》，询问“我年假5天，加上周末能连休几天？”，系统能准确提取制度信息并进行逻辑推理。
  - **动态计算补全**：当问题涉及具体的数值推演时，系统能自主调用计算器工具完成计算。
  - **边界识别**：询问系统文档以外的信息时，系统能识别能力边界，明确拒答来避免大模型幻觉。

## 4. 产品范围与 MVP 边界
### 4.1 In-Scope (本次包含)
- 单文件（PDF/TXT）解析与本地向量化处理。
- 本地检索增强（混合检索 + 重排序）。
- 基于 LangGraph 的状态图智能体（Agent）决策流程。
- **基于 Chainlit 的 Web 交互界面**（原生展示对话与思考过程）。
- 基础工具链：私有知识库检索工具、计算器工具。

### 4.2 Out-of-Scope (未来规划)
- 复杂的账号体系、权限管控与多租户隔离。
- 多文件并发处理与大规模文档管理。
- 会话历史持久化存储与大规模云端部署。

## 5. 功能需求详情
| 模块 | 功能点 | 详细描述 | 优先级 |
| :--- | :--- | :--- | :--- |
| **数据管道** | 文档解析与切分 | 支持加载单份 PDF/TXT，基于 `RecursiveCharacterTextSplitter` 按照预设策略（如 chunk_size=500, overlap=50）进行语义分块。 | P0 |
| **向量存储** | 本地索引化 | 使用本地向量数据库存储文本块及其 Embedding，建立基础召回能力。 | P0 |
| **检索增强** | 混合检索与重排序 | **核心链路**：双路召回（向量检索 + BM25 关键词检索） -> RRF (倒数排名融合) 合并 -> 本地 Reranker 精排 Top-K。 | P0 |
| **智能体路由** | LangGraph 编排 | 构建状态图 (StateGraph)，实现大模型对用户意图的理解，自主决定直接回答或路由到对应工具（RAG Retriever / Calculator 工具）。 | P0 |
| **交互界面** | Web 可视化交互 | 使用 Chainlit 构建对话界面，提供流式输出响应，并在前端原生折叠/展开 Agent 的完整推理轨迹 (Thought/Action/Observation) 与工具调用参数。 | P1 |

## 6. 系统架构与技术栈约束
### 6.1 技术选型
- **大语言模型 (LLM)**：**DeepSeek API (`deepseek-v4-flash`)**。由于 `deepseek-chat` 模型名已弃用，采用最新的 `deepseek-v4-flash`（非思考模式）来驱动 Agent 工具调用。
- **前端交互框架**：**Chainlit**（专门用于 LLM Agent 的快速 Web UI，天然支持 LangGraph 中间步骤的展示）。
- **核心编排框架**：**LangChain** + **LangGraph** (严格基于 Graph 范式实现 Agent 状态流转，替代旧版 `initialize_agent`)。
- **Embedding / 向量库**：`BAAI/bge-small-zh-v1.5` (智源开源中文 Embedding, 512 维) + `FAISS` (CPU 版, L2 归一化等价余弦相似度)。`query` 侧自动拼接 BGE 官方中文检索指令前缀以提升召回质量。~~原选型: `all-MiniLM-L6-v2` (英文)~~
- **BM25 检索**：`rank-bm25` + `jieba` 中文分词 (与中英混排正则配合)。
- **重排序 (Reranker)**：`BAAI/bge-reranker-base` (中文 Cross-Encoder, 智源开源)。~~原选型: `ms-marco-MiniLM-L-6-v2` (英文, 对中文语义无意义)~~

### 6.2 架构流转说明
系统采用 LangGraph 构建循环状态机：
`User Input` -> `Agent Node (LLM决策)` <-> `Tool Node (执行检索或计算)` -> `Final Response`。

## 7. 非功能需求与配置项
- **环境配置 (.env)**：项目需通过 `.env` 文件管理敏感信息与环境配置，至少包含 `DEEPSEEK_API_KEY` 与 `DEEPSEEK_API_BASE` (`https://api.deepseek.com`)。
- **HuggingFace 模型缓存与环境变量**：项目使用本地 HuggingFace 模型（Embedding + Reranker），通过环境变量控制缓存位置与网络行为。本节列出全部相关变量，避免在不同开发机上行为不一致。

  | 变量 | 必填 | 默认值 | 作用 |
  | :--- | :---: | :--- | :--- |
  | `HF_HOME` | 推荐 | `~/.cache/huggingface` | HuggingFace 缓存根目录。**项目约定设为 `<项目根>`**（不是 `<项目根>/hub`），huggingface_hub 会自动追加 `/hub` 子目录。模型实际存放于 `<HF_HOME>/hub/models--*`。 |
  | `HF_ENDPOINT` | 推荐 | `https://huggingface.co` | 模型下载镜像源。**项目约定设为 `https://hf-mirror.com`**（国内镜像，加速下载）。 |
  | `HF_HUB_OFFLINE` | 可选 | `0` | `1` = 纯离线模式（强制使用本地缓存，禁止联网），适用于模型已下载完成的开发场景；`0` = 允许联网下载新模型。 |
  | `HF_HUB_DISABLE_SYMLINKS_WARNING` | 可选 | `0` | `1` = 关闭 Windows symlink 警告（因 Windows 默认不开启开发者模式，HF 缓存会以"复制"方式存储，磁盘占用更高但不报错）。 |

  **一键设置**：项目根目录提供 [`../setup_env.bat`](../setup_env.bat)（cmd.exe 兼容）与 [`../setup_env.ps1`](../setup_env.ps1)（PowerShell），执行后自动配置上述 4 个变量，作用范围为当前 shell 会话。如需永久生效，使用 `setx` 命令（需管理员 cmd）。

- **响应性能**：基于本地 CPU 运行 Reranker 时，端到端问答延迟应控制在合理范围内（可通过控制召回数量 `top_k=8` 及精排数量 `top_n=3` 来提升速度）。DeepSeek API 调用需考虑网络延迟。
- **Token 消耗控制**：精排后传入大模型的 Context 严格限制在 Top-3（建议总字数 < 2000字），避免超长上下文导致处理变慢或出现 "Lost in the middle" 问题。
- **可观测性**：系统需支持追踪与输出 Agent 的中间决策步骤，通过 **Chainlit** 的 Step 功能在 Web 界面原生展示调用的工具名称、输入参数及观测结果。

## 8. 测试与验收标准 (Acceptance Criteria)
### 8.1 检索评估 (离线评估)
- **Hit Rate @ 3 测试**：构建 5-10 个基于文档的 Q&A 对（`test_queries.json`），单独运行检索器评估 `Hit Rate@3`（即正确答案是否出现在 Rerank 后的前 3 条中），并与纯向量检索对比，验证混合检索效果。
### 8.2 Agent 轨迹验收 (在线体验)
- **工具调用准确率**：输入如“帮我算一下，如果我有5天年假，连上前后的周末，总共能休息多少天？”等混合任务，系统必须同时或按序调用 `RAG工具` 和 `计算器工具`。
- **鲁棒性与防幻觉测试**：输入文档完全不相关的问题（如“今天天气如何”），RAG 工具返回空或低分后，系统应识别边界，明确回复“知识库中未找到相关信息，请补充资料”，严禁大模型凭空捏造。

## 9. 变更记录 (Changelog)
> PRD 是"活文档"，随实现演进。本节记录与原初版不一致的关键决策及其理由，方便团队/未来维护者回溯。

| 日期 | 版本 | 变更项 | 原选型 | 新选型 | 理由 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-07-29 | V1.1.1 | §6.1 Embedding | `sentence-transformers (all-MiniLM-L6-v2)` | `BAAI/bge-small-zh-v1.5` (512 维) | all-MiniLM-L6-v2 是英文模型，对中文语义召回质量差；BGE 中文系列是 BAAI 智源开源的同等规模中文专用模型，中文 RAG 场景 SOTA。 |
| 2026-07-29 | V1.1.1 | §6.1 Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `BAAI/bge-reranker-base` | MS MARCO 训练数据为英文 MS 搜索引擎 query，对中文无意义；BGE Reranker 在中文 Rerank 榜单 SOTA。 |
| 2026-07-29 | V1.1.1 | §6.1 BM25 配套 | `rank-bm25` 单用 | `rank-bm25` + `jieba` 中文分词 | 英文场景 BM25 单用即可，中文必须先分词；用 jieba 精确模式 + 英文正则实现中英混排分词。 |
| 2026-07-29 | V1.1.1 | (新增) §8.1 离线评估 | 无 | `evaluate_retriever.py` + `test_queries.json` | PRD §8.1 明确要求"Hit Rate@3 测试并与纯向量检索对比"，此前未实现；新增脚本可量化验证混合检索相对纯向量检索的提升幅度。 |
| 2026-07-29 | V1.1.1 | (新增) FAISS 索引持久化 | 无 | 按文件 MD5 缓存 `faiss_index/<hash>/` | 避免每次上传文档都重新 Embedding；二次启动提速 10x。 |
| 2026-07-29 | V1.1.1 | (新增) LLM retry 机制 | 无 | `tenacity` 指数退避 3 次 | 生产级鲁棒性，规避 DeepSeek API 偶发网络抖动 / 限流。 |
| 2026-07-29 | V1.1.2 | (新增) §7 HF 缓存与环境变量 | 仅在 §6.1 散落提及 | 新增子节明确列出 4 个环境变量 + 一键设置脚本 | 实现侧已有 `setup_env.bat` / `setup_env.ps1`，但 PRD 未文档化；新成员上手时容易漏配导致重复下载模型。补齐后任何人按文档即可正确配置。 |
| 2026-07-29 | V1.1.2 | (新增) `setup_env.bat` / `setup_env.ps1` | 无 | 一键环境变量配置脚本 | 解决"每次新开 cmd 都要手动 set 4 个变量"的痛点；统一团队配置入口。 |

> 维护建议：每次技术决策变更，先在 PR/Commit 末尾追加一行，再同步本表。

