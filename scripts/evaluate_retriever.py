"""
检索器离线评估脚本
==================

依据 PRD-1.md §8.1 验收标准:
    - 构建 5-10 个基于文档的 Q&A 对 (test_queries.json)
    - 运行评估 Hit Rate@K
    - 与纯向量检索对比, 验证混合检索 (BM25 + RRF + Reranker) 效果

评估指标
--------
- **Hit Rate@K** (核心): 期望答案是否出现在前 K 条结果中 (子串匹配)
- **MRR** (Mean Reciprocal Rank): 首个命中位置的倒数求平均
- **平均耗时**: 单条 query 端到端检索耗时

性能特性 (V1.1.1 接入 model_pool)
--------------------------------
- **Embedding / Reranker 进程内单例**: 跨多个检索器复用, 不重复加载权重。
- **FAISS 索引按文件 MD5 磁盘缓存**: 同一份文档第二次跑评估,
  跳过 ``切分 -> Embedding -> 构建 FAISS`` 全流程, 提速 10-20x。
- 缓存根目录: ``<项目根>/faiss_index_cache/<md5>/``。

用法
----
    # 1) 用默认 test_queries.json 评估
    python evaluate_retriever.py 公司休假管理制度.pdf

    # 2) 指定自定义测试集
    python evaluate_retriever.py 公司休假管理制度.pdf my_queries.json

    # 3) 输出完整 JSON 报告
    python evaluate_retriever.py 公司休假管理制度.pdf --output report.json

    # 4) 安静模式 (只看汇总, 不打印每条详情)
    python evaluate_retriever.py 公司休假管理制度.pdf --quiet

退出码
------
- 0: 评估完成
- 1: 测试集为空 / 文档加载失败 / 评估过程中出错
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document

# 复用前序阶段成果
from core.data_loader import load_and_split
from core.hybrid_retriever import HybridRetriever
# Phase 2 P0 补强: 走 model_pool, 复用 Embedding 单例 + FAISS MD5 缓存
from core.model_pool import (
    get_or_build_index,
    get_reranker,
)


# ============================================================
# 0. 让脚本既能作为模块导入, 也能直接运行
# ============================================================
# 直接运行 (python scripts/evaluate_retriever.py) 时,
# 需要把项目根目录加进 sys.path, 才能 import core.*
# 如果是 python -m scripts.evaluate_retriever 跑, 则不需要这段。
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_CURRENT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# ============================================================
# 1. 内置默认测试集 (公司休假管理制度典型场景)
# ============================================================
# 当外部 test_queries.json 不存在时, 使用此默认集;
# 用户应基于实际文档内容校对 "answers" 字段, 以保证评估的客观性。
DEFAULT_TEST_QUERIES: List[Dict[str, Any]] = [
    {
        "query": "年假需要提前几天申请?",
        "answer": "3 个工作日",
        "category": "年假",
        "note": "测试关键词命中 (3 个工作日)"
    },
    {
        "query": "年假可以分几次休?",
        "answer": "1 次",
        "category": "年假",
        "note": "测试语义检索"
    },
    {
        "query": "事假一年最多能请多少天?",
        "answer": "5 天",
        "category": "事假",
        "note": "测试数字类答案"
    },
    {
        "query": "事假累计超过 20 天怎么办?",
        "answer": "不予审批",
        "category": "事假",
        "note": "测试条件规则"
    },
    {
        "query": "病假需要提供什么证明?",
        "answer": "医院开具的病假证明",
        "category": "病假",
        "note": "测试长答案匹配"
    },
    {
        "query": "年假未休怎么补偿?",
        "answer": "折算",
        "category": "年假",
        "note": "测试模糊语义"
    },
    {
        "query": "婚假有几天?",
        "answer": "10 天",
        "category": "婚假",
        "note": "测试单一关键词强匹配"
    },
    {
        "query": "今天北京天气怎么样?",
        "answer": "知识库中未找到",
        "category": "边界测试",
        "note": "测试拒答能力 (期望所有 top-k 都不命中)"
    },
    {
        "query": "丧假如何申请?",
        "answer": "部门经理",
        "category": "丧假",
        "note": "测试流程类问题"
    },
    {
        "query": "产假有多少天?",
        "answer": "158 天",
        "category": "产假",
        "note": "测试数字 + 类别组合"
    },
]


# ============================================================
# 2. 配置与数据结构
# ============================================================
@dataclass
class EvalConfig:
    """评估参数, 集中管理."""

    # 同时评估 Hit Rate@1 / @3 / @5, 便于多角度对比
    hit_rate_ks: Tuple[int, ...] = (1, 3, 5)
    # 单次召回的"最大"数量, 必须 >= max(hit_rate_ks)
    retrieval_top_k: int = 5
    # 报告输出路径 (None = 不导出)
    output_path: Optional[str] = None
    # 是否打印每条 query 详情
    verbose: bool = True


@dataclass
class EvalQuery:
    """单条测试 query."""

    query: str
    answers: List[str]                  # 期望答案列表 (任一命中即可)
    category: str = "default"
    note: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EvalQuery":
        """从 dict 构造, 兼容 answer / answers 两种字段名."""
        if "query" not in d:
            raise ValueError(f"测试集条目缺少 'query' 字段: {d}")

        # 兼容 'answer' (str) 与 'answers' (List[str])
        if "answers" in d:
            raw_answers = d["answers"]
        elif "answer" in d:
            raw_answers = d["answer"]
        else:
            raise ValueError(
                f"测试集条目缺少 'answer' 或 'answers' 字段: {d}"
            )

        if isinstance(raw_answers, str):
            answers = [raw_answers]
        elif isinstance(raw_answers, list):
            answers = [str(a) for a in raw_answers]
        else:
            raise ValueError(f"'answer' 字段类型必须为 str 或 list: {d}")

        return cls(
            query=str(d["query"]).strip(),
            answers=[a.strip() for a in answers if a.strip()],
            category=str(d.get("category", "default")),
            note=str(d.get("note", "")),
        )


@dataclass
class EvalDetail:
    """单条 query 在单个检索器下的评估结果."""

    query: str
    category: str
    expected_answers: List[str]
    first_hit_rank: Optional[int]        # 首个命中的下标 (1-based), 未命中为 None
    top_preview: List[Dict[str, str]]    # Top-3 文档预览 [{rank, preview}, ...]
    latency_ms: float
    note: str = ""


# ============================================================
# 3. 测试集加载
# ============================================================
def load_test_queries(json_path: str) -> List[EvalQuery]:
    """
    从 JSON 加载测试集, 兼容两种格式:
    - List[{"query": str, "answer": str, "category"?, "note"?}]
    - List[{"query": str, "answers": List[str], "category"?, "note"?}]

    Parameters
    ----------
    json_path : str
        测试集 JSON 文件路径; 若文件不存在, 自动使用内置默认测试集。

    Returns
    -------
    List[EvalQuery]
    """
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            raw: Any = json.load(f)
        if not isinstance(raw, list):
            raise ValueError(
                f"测试集 JSON 顶层必须是 list, 实际是 {type(raw).__name__}"
            )
        queries = [EvalQuery.from_dict(item) for item in raw]
        print(
            f"[evaluate] 已从 {json_path} 加载 {len(queries)} 条测试 query"
        )
    else:
        print(
            f"[evaluate] 未找到 {json_path}, 自动使用内置默认测试集 "
            f"({len(DEFAULT_TEST_QUERIES)} 条, 适用于公司休假管理制度类文档)"
        )
        queries = [EvalQuery.from_dict(d) for d in DEFAULT_TEST_QUERIES]

    # 过滤空 query
    valid: List[EvalQuery] = [q for q in queries if q.query and q.answers]
    if not valid:
        raise ValueError("[evaluate] 测试集为空, 请检查 JSON 文件。")
    return valid


# ============================================================
# 4. 命中判定
# ============================================================
def find_first_hit_rank(
    documents: Sequence[Document],
    expected_answers: Sequence[str],
) -> Optional[int]:
    """
    在 documents 中查找第一个包含任一期望答案的文档下标 (1-based)。

    实现: 子串匹配 (case-insensitive), 适合"答案是一段短语"的中文场景。
    - 不使用 LLM-as-judge, 保证评估客观可复现
    - 不使用 BLEU / Rouge 等文本相似度, 避免引入额外依赖

    Returns
    -------
    Optional[int]
        首个命中的下标 (1-based); 未命中返回 None.
    """
    for i, doc in enumerate(documents, start=1):
        text = doc.page_content.lower()
        for ans in expected_answers:
            if ans.lower() in text:
                return i
    return None


def make_doc_preview(doc: Document, max_len: int = 80) -> str:
    """把单个 Document 折叠成单行预览."""
    text = doc.page_content.replace("\n", " ").strip()
    if len(text) > max_len:
        text = text[:max_len] + "..."
    return text


# ============================================================
# 5. 评估器 (支持任意实现 retrieve(query) 的检索器)
# ============================================================
def evaluate_retriever(
    retriever_name: str,
    retrieve_fn,                           # Callable[[str], List[Document]]
    queries: List[EvalQuery],
    config: EvalConfig,
) -> Dict[str, Any]:
    """
    跑完所有 query, 返回汇总指标 + 详情。

    Parameters
    ----------
    retriever_name : str
        检索器名, 仅用于报告展示。
    retrieve_fn : Callable[[str], List[Document]]
        检索函数; 既可传 ``vector_manager.retrieve`` 也可传 ``hybrid.retrieve``。
    queries : List[EvalQuery]
        测试 query 列表。
    config : EvalConfig
        评估配置。

    Returns
    -------
    Dict[str, Any]
        {
            "retriever": str,
            "total_queries": int,
            "latency_ms_avg": float,
            "hit_rate": {"@1": float, "@3": float, "@5": float},
            "mrr": float,
            "details": List[Dict]
        }
    """
    details: List[EvalDetail] = []

    for q in queries:
        t0 = time.perf_counter()
        docs: List[Document] = retrieve_fn(q.query)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        first_hit = find_first_hit_rank(docs, q.answers)

        details.append(
            EvalDetail(
                query=q.query,
                category=q.category,
                expected_answers=q.answers,
                first_hit_rank=first_hit,
                top_preview=[
                    {
                        "rank": str(i + 1),
                        "preview": make_doc_preview(d),
                    }
                    for i, d in enumerate(docs[: max(config.hit_rate_ks)])
                ],
                latency_ms=latency_ms,
                note=q.note,
            )
        )

    n = len(details)
    summary: Dict[str, Any] = {
        "retriever": retriever_name,
        "total_queries": n,
        "latency_ms_avg": (
            sum(d.latency_ms for d in details) / n if n else 0.0
        ),
        "hit_rate": {},
        "mrr": 0.0,
        "details": [
            {
                "query": d.query,
                "category": d.category,
                "expected": d.expected_answers,
                "first_hit_rank": d.first_hit_rank,
                "top_preview": d.top_preview,
                "latency_ms": round(d.latency_ms, 2),
                "note": d.note,
            }
            for d in details
        ],
    }

    # Hit Rate@K
    for k in config.hit_rate_ks:
        hits = sum(
            1 for d in details
            if d.first_hit_rank is not None and d.first_hit_rank <= k
        )
        summary["hit_rate"][f"@{k}"] = hits / n if n else 0.0

    # MRR (基于所有命中, 取最深的首个命中位置)
    rr_sum = 0.0
    for d in details:
        if d.first_hit_rank is not None:
            rr_sum += 1.0 / d.first_hit_rank
    summary["mrr"] = rr_sum / n if n else 0.0

    return summary


# ============================================================
# 6. 报告输出
# ============================================================
def _pct(x: float) -> str:
    """格式化为百分比字符串."""
    return f"{x * 100:6.1f}%"


def _pp(x: float) -> str:
    """格式化为百分点差 (带正负号)."""
    sign = "+" if x >= 0 else ""
    return f"{sign}{x * 100:5.1f}pp"


def print_comparison_report(
    baseline: Dict[str, Any],
    hybrid: Dict[str, Any],
) -> None:
    """
    打印纯向量 vs 混合检索的对比表格 (终端可读).
    """
    print("\n" + "=" * 78)
    print("  检索器离线评估对比 (Hit Rate@K / MRR)")
    print("=" * 78)

    # 表头
    header = (
        f"{'指标':<18} {'纯向量 (FAISS)':>20} "
        f"{'混合 (+BM25+RRF+Rerank)':>25} {'提升':>10}"
    )
    print(header)
    print("-" * 78)

    # Hit Rate@K 行
    for k in (1, 3, 5):
        b = baseline["hit_rate"].get(f"@{k}", 0.0)
        h = hybrid["hit_rate"].get(f"@{k}", 0.0)
        print(
            f"{'Hit Rate@' + str(k):<18} "
            f"{_pct(b):>20} {_pct(h):>25} {_pp(h - b):>10}"
        )

    # MRR 行
    b_mrr, h_mrr = baseline["mrr"], hybrid["mrr"]
    print(
        f"{'MRR':<18} {b_mrr:>20.3f} {h_mrr:>25.3f} {_pp(h_mrr - b_mrr):>10}"
    )

    # 耗时行
    b_lat, h_lat = baseline["latency_ms_avg"], hybrid["latency_ms_avg"]
    print("-" * 78)
    print(
        f"{'平均耗时 (ms)':<18} {b_lat:>20.1f} {h_lat:>25.1f} "
        f"{(h_lat - b_lat):>+10.1f}"
    )
    print("=" * 78)

    # 结论
    h3 = hybrid["hit_rate"].get("@3", 0.0)
    b3 = baseline["hit_rate"].get("@3", 0.0)
    diff_pp = (h3 - b3) * 100
    if h3 > b3:
        print(
            f"\n✅ 混合检索在 Hit Rate@3 上比纯向量检索提升 {diff_pp:+.1f}pp, "
            f"验证了 BM25 + RRF + Reranker 的有效性。"
        )
    elif h3 == b3:
        print(
            "\n⚖️  混合检索与纯向量检索在 Hit Rate@3 上持平, "
            "建议检查测试集质量 / Reranker 模型 / chunk_size 参数。"
        )
    else:
        print(
            f"\n⚠️  混合检索在 Hit Rate@3 上比纯向量检索低 {abs(diff_pp):.1f}pp, "
            "建议检查: 1) Reranker 是否过强过滤 2) chunk_size 是否过小 3) 测试集答案是否准确"
        )


def print_query_details(result: Dict[str, Any], retriever_name: str) -> None:
    """
    打印每条 query 的详情, 便于人工核对 (调试必备).
    """
    print(f"\n----- [{retriever_name}] 详细结果 ({result['total_queries']} 条) -----")
    for d in result["details"]:
        mark = "✅" if d["first_hit_rank"] else "❌"
        rank_info = (
            f" 首个命中: #{d['first_hit_rank']}" if d["first_hit_rank"] else " 未命中"
        )
        print(f"\n{mark} Q: {d['query']}   (latency={d['latency_ms']}ms)")
        print(f"   期望: {d['expected']}{rank_info}")
        if d["note"]:
            print(f"   备注: {d['note']}")
        for tp in d["top_preview"]:
            print(f"   #{tp['rank']} {tp['preview']}")


# ============================================================
# 7. 主流程
# ============================================================
def run_evaluation(
    file_path: str,
    test_queries_path: str = "test_queries.json",
    config: Optional[EvalConfig] = None,
) -> Dict[str, Any]:
    """
    端到端评估入口 (供脚本 / 测试用例复用).

    Parameters
    ----------
    file_path : str
        待评估的 PDF/TXT 文档路径。
    test_queries_path : str
        测试集 JSON 路径, 不存在则用内置默认。
    config : Optional[EvalConfig]
        评估配置, None 时用默认。

    Returns
    -------
    Dict[str, Any]
        {"baseline": ..., "hybrid": ..., "queries": ...}
    """
    if config is None:
        config = EvalConfig()

    # 1) 加载测试集
    queries = load_test_queries(test_queries_path)
    print(f"[evaluate] 共 {len(queries)} 条有效 query\n")

    # 2) 加载 + 切分
    print(f"[evaluate] 加载文档: {file_path}")
    chunks = load_and_split(file_path=file_path)
    print(f"[evaluate] 切分完成: {len(chunks)} 个 chunk\n")

    # 3) 走 model_pool 快路径: 按文件 MD5 命中/重建 FAISS 索引
    #    同一份文档第二次跑, 直接 load_local 跳过 Embedding 重建 (10x 提速)
    print("[evaluate] 准备索引 (model_pool 缓存: 单例 Embedding + MD5 磁盘缓存)...")
    cached = get_or_build_index(file_path=file_path, chunks=chunks)
    print(
        f"[evaluate] 索引就绪: {cached.num_chunks} chunks "
        f"(md5={cached.file_md5[:8]}...)\n"
    )

    # 4) 构造两个检索器, 共用同一份 FAISS 索引 + 同一份 chunks
    #    - vector_baseline: 直接复用 cached.vector_manager (零成本)
    #    - hybrid:         注入 vector_manager + Reranker 单例,
    #                     build() 会跳过 FAISS 重建, 仅内存级重建 BM25
    print("[evaluate] 构造纯向量基线 (复用 cached.vector_manager)...")
    vector_baseline = cached.vector_manager

    print("[evaluate] 构造混合检索器 (复用 FAISS + Reranker 单例)...")
    hybrid = HybridRetriever(
        vector_manager=cached.vector_manager,
        reranker=get_reranker(),
    ).build(documents=cached.chunks)

    # 5) 跑评估
    # 基线 retrieve 需要传 top_k 参数, 包装一层闭包保证签名一致
    def baseline_retrieve(query: str) -> List[Document]:
        return vector_baseline.retrieve(query=query, top_k=config.retrieval_top_k)

    print("\n[evaluate] 开始评估纯向量检索...")
    baseline_result = evaluate_retriever(
        retriever_name="纯向量检索 (FAISS only)",
        retrieve_fn=baseline_retrieve,
        queries=queries,
        config=config,
    )

    print("[evaluate] 开始评估混合检索...")
    hybrid_result = evaluate_retriever(
        retriever_name="混合检索 (BM25 + RRF + BGE-Reranker)",
        retrieve_fn=hybrid.retrieve,
        queries=queries,
        config=config,
    )

    # 6) 打印报告
    print_comparison_report(baseline_result, hybrid_result)
    if config.verbose:
        print_query_details(baseline_result, "纯向量检索")
        print_query_details(hybrid_result, "混合检索")

    report = {
        "file_path": os.path.abspath(file_path),
        "num_chunks": len(chunks),
        "queries": [q.query for q in queries],
        "baseline": baseline_result,
        "hybrid": hybrid_result,
    }

    # 7) 保存 JSON 报告
    if config.output_path:
        with open(config.output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n[evaluate] 完整报告已保存至: {config.output_path}")

    return report


def main() -> int:
    """CLI 入口, 返回退出码."""
    parser = argparse.ArgumentParser(
        description=(
            "检索器离线评估脚本 - 对比纯向量检索 vs 混合检索 "
            "(BM25 + RRF + BGE-Reranker) 的 Hit Rate@K 与 MRR"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python evaluate_retriever.py 公司休假管理制度.pdf\n"
            "  python evaluate_retriever.py 公司休假管理制度.pdf my_queries.json\n"
            "  python evaluate_retriever.py 公司休假管理制度.pdf --output report.json\n"
        ),
    )
    parser.add_argument(
        "file_path",
        help="待评估的 PDF / TXT 文档路径",
    )
    parser.add_argument(
        "test_queries",
        nargs="?",
        default="test_queries.json",
        help="测试集 JSON 路径 (默认: ./test_queries.json; 不存在则用内置默认)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="单次最大召回数量 (默认 5, 需 >= max(hit_rate_ks))",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="完整评估报告输出 JSON 路径",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="安静模式: 只打印汇总表, 不打印每条 query 详情",
    )
    args = parser.parse_args()

    if not os.path.exists(args.file_path):
        print(f"[evaluate] [错误] 文档不存在: {args.file_path}", file=sys.stderr)
        return 1

    config = EvalConfig(
        retrieval_top_k=args.top_k,
        output_path=args.output,
        verbose=not args.quiet,
    )

    try:
        run_evaluation(
            file_path=args.file_path,
            test_queries_path=args.test_queries,
            config=config,
        )
        return 0
    except Exception as exc:
        print(f"\n[evaluate] [异常] 评估失败: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
