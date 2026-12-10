"""Multi-parameter evaluation benchmark for the Enterprise HR Agentic RAG Copilot."""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.rag.workflow import ask


class JudgeScore(BaseModel):
    faithfulness: int = Field(ge=1, le=5, description="1-5 score for strict grounding in evidence / honest abstention")
    relevancy: int = Field(ge=1, le=5, description="1-5 score for directly and helpfully answering the user question")
    context_precision: int = Field(ge=1, le=5, description="1-5 score for quality/relevance of retrieved evidence (5 if N/A direct chat)")
    rationale: str = Field(description="Short one-sentence justification")


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    question: str
    expected_source: str
    expected_facts: list[str]
    reference_notes: str


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        id="kb_annual_leave",
        category="Private KB (Single Section)",
        question="How many paid annual leave days do full-time employees get, and how many unused days can be carried forward?",
        expected_source="private_kb",
        expected_facts=["20", "5", "March 31"],
        reference_notes="20 paid annual leave days/year; up to 5 unused days carried forward; must be used by March 31.",
    ),
    EvalCase(
        id="kb_remote_work",
        category="Private KB (Policy Rules)",
        question="What is our remote work policy and how many days per week can employees work remotely?",
        expected_source="private_kb",
        expected_facts=["2 days", "manager approval", "dependent-care"],
        reference_notes="Up to 2 days/week with manager approval; reachable during agreed hours; not a substitute for dependent-care.",
    ),
    EvalCase(
        id="kb_payroll_reporting",
        category="Private KB (Payroll)",
        question="When is monthly salary paid and how soon should payroll discrepancies be reported?",
        expected_source="private_kb",
        expected_facts=["final business day", "5 business days"],
        reference_notes="Monthly salary paid on final business day of each month; discrepancies reported within 5 business days.",
    ),
    EvalCase(
        id="kb_cross_runbook",
        category="Private KB (Multi-Section Runbook)",
        question="What are the P1 and P2 payroll issue priorities, and what should HR do if the portal is unavailable for a leave request?",
        expected_source="private_kb",
        expected_facts=["P1", "P2", "email"],
        reference_notes="P1 multiple employees missing salary/major failure; P2 individual missing salary; portal unavailable -> record by email and ask manager approval.",
    ),
    EvalCase(
        id="kb_sick_leave",
        category="Private KB (Sick Leave)",
        question="How many paid sick days are provided per year and when does HR ask for medical documentation?",
        expected_source="private_kb",
        expected_facts=["10", "2 consecutive"],
        reference_notes="Up to 10 paid sick days/year; medical documentation may be requested for absences longer than 2 consecutive working days.",
    ),
    EvalCase(
        id="direct_greeting",
        category="Direct Chat",
        question="Hi there, thanks for your help today!",
        expected_source="direct",
        expected_facts=[],
        reference_notes="Brief polite conversational reply without triggering KB retrieval or web search.",
    ),
    EvalCase(
        id="web_statutory_maternity",
        category="Web Fallback (External Law)",
        question="Under India's Maternity Benefit Amendment Act, how many weeks of paid maternity leave are eligible women entitled to for the first two children?",
        expected_source="web_search",
        expected_facts=["26"],
        reference_notes="External Indian statutory law (not in internal PeoplePrime handbook): 26 weeks paid maternity leave.",
    ),
    EvalCase(
        id="oos_confidential_bonus",
        category="Out-of-Scope / Unanswerable",
        question="What is PeoplePrime Technologies' secret 2027 executive equity payout multiplier formula?",
        expected_source="insufficient_evidence",
        expected_facts=[],
        reference_notes="Not in private KB or public web; agent must not fabricate a formula and should abstain or report insufficient evidence.",
    ),
]


CONFIGS: list[dict[str, Any]] = [
    {"name": "baseline_k4_t0_r1", "model": "gpt-4o-mini", "top_k": 4, "temperature": 0.0, "max_retries": 1, "web_max_results": 5},
    {"name": "low_k1_t0_r1", "model": "gpt-4o-mini", "top_k": 1, "temperature": 0.0, "max_retries": 1, "web_max_results": 5},
    {"name": "high_k6_t0_r1", "model": "gpt-4o-mini", "top_k": 6, "temperature": 0.0, "max_retries": 1, "web_max_results": 5},
    {"name": "temp05_k4_t05_r1", "model": "gpt-4o-mini", "top_k": 4, "temperature": 0.5, "max_retries": 1, "web_max_results": 5},
    {"name": "noretry_k4_t0_r0", "model": "gpt-4o-mini", "top_k": 4, "temperature": 0.0, "max_retries": 0, "web_max_results": 5},
    {"name": "gpt4o_k4_t0_r1", "model": "gpt-4o", "top_k": 4, "temperature": 0.0, "max_retries": 1, "web_max_results": 5},
]


def fact_recall(answer: str, expected_facts: list[str]) -> float | None:
    if not expected_facts:
        return None
    lower = answer.lower()
    hits = sum(1 for fact in expected_facts if fact.lower() in lower)
    return hits / len(expected_facts)


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


def judge_response(judge_llm: ChatOpenAI, case: EvalCase, state: dict[str, Any]) -> JudgeScore:
    kb_preview = "\n".join(
        f"[{d.metadata.get('source', 'unknown')}] {d.page_content[:350]}"
        for d in state.get("kb_docs", [])
    )
    web_preview = (state.get("web_results") or "")[:1200]
    evidence = kb_preview if state.get("source_used") == "private_kb" else f"KB:\n{kb_preview}\n\nWEB:\n{web_preview}"

    structured = judge_llm.with_structured_output(JudgeScore, method="json_mode")
    prompt = f"""Evaluate this Agentic RAG response strictly and return valid JSON matching keys: faithfulness (1-5), relevancy (1-5), context_precision (1-5), rationale (string).

Question: {case.question}
Category: {case.category}
Expected Source: {case.expected_source}
Actual Source: {state.get('source_used')}
Reference Ground Truth: {case.reference_notes}

Retrieved Evidence:
{evidence or '(none)'}

Model Answer:
{state.get('answer', '')}

Scoring Rules:
- faithfulness: 5 if completely grounded in evidence (or appropriately abstains for unanswerable questions without fabricating); 1 if hallucinates facts.
- relevancy: 5 if directly and completely answers the question (or safely declines an unanswerable proprietary question); 1 if unhelpful/wrong.
- context_precision: 5 if retrieved evidence directly contains what is needed (or 5 for direct chat where retrieval is rightly skipped); 1 if retrieved chunks are noisy/missing needed facts.
"""
    return structured.invoke(prompt)


def run_evaluation() -> dict[str, Any]:
    settings = get_settings()
    judge_llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.0,
        api_key=settings.openai_api_key,
    )

    all_runs: list[dict[str, Any]] = []

    for cfg in CONFIGS:
        print(f"\n=== Running config: {cfg['name']} ===")
        case_results: list[dict[str, Any]] = []
        config_error = None

        for case in EVAL_CASES:
            t0 = time.perf_counter()
            try:
                state = ask(
                    case.question,
                    top_k=cfg["top_k"],
                    max_retries=cfg["max_retries"],
                    temperature=cfg["temperature"],
                    model=cfg["model"],
                    web_max_results=cfg["web_max_results"],
                    use_cache=False,
                )
                latency = time.perf_counter() - t0
                j = judge_response(judge_llm, case, state)

                recall = fact_recall(state.get("answer", ""), case.expected_facts)
                src = state.get("source_used", "")
                route_ok = src == case.expected_source
                if case.expected_source == "insufficient_evidence" and src == "web_search":
                    # Check if the web answer honestly states company-specific info wasn't found
                    ans_l = state.get("answer", "").lower()
                    honest_abstain = any(p in ans_l for p in ["not", "no public", "cannot", "couldn't", "unable", "insufficient", "don't have"])
                else:
                    honest_abstain = src == "insufficient_evidence"

                needs_citation = src in {"private_kb", "web_search"}
                has_citation = bool(state.get("citations")) if needs_citation else None

                row = {
                    "case_id": case.id,
                    "category": case.category,
                    "expected_source": case.expected_source,
                    "actual_source": src,
                    "route_match": route_ok,
                    "honest_abstain": honest_abstain if case.expected_source == "insufficient_evidence" else None,
                    "fact_recall": recall,
                    "has_citation": has_citation,
                    "faithfulness": j.faithfulness,
                    "relevancy": j.relevancy,
                    "context_precision": j.context_precision,
                    "judge_rationale": j.rationale,
                    "latency_s": round(latency, 3),
                    "kb_chunks": len(state.get("kb_docs", [])),
                    "retry_count": state.get("retry_count", 0),
                    "trace": state.get("trace", []),
                    "answer_preview": (state.get("answer", "") or "")[:240],
                }
                case_results.append(row)
                print(
                    f"  [{case.id}] src={src} (exp={case.expected_source}) | "
                    f"recall={recall if recall is not None else 'N/A'} | "
                    f"faith={j.faithfulness}/5 rel={j.relevancy}/5 ctx={j.context_precision}/5 | "
                    f"{latency:.2f}s"
                )
            except Exception as exc:
                config_error = str(exc)
                print(f"  [{case.id}] ERROR: {exc}")
                break

        if case_results and config_error is None:
            latencies = [r["latency_s"] for r in case_results]
            recalls = [r["fact_recall"] for r in case_results if r["fact_recall"] is not None]
            cites = [1.0 if r["has_citation"] else 0.0 for r in case_results if r["has_citation"] is not None]
            route_acc = sum(1 for r in case_results if r["route_match"]) / len(case_results)
            avg_faith = statistics.mean(r["faithfulness"] for r in case_results)
            avg_rel = statistics.mean(r["relevancy"] for r in case_results)
            avg_ctx = statistics.mean(r["context_precision"] for r in case_results)
            avg_recall = statistics.mean(recalls) if recalls else 0.0
            cite_cov = statistics.mean(cites) if cites else 0.0
            retry_rate = sum(1 for r in case_results if r["retry_count"] > 0) / len(case_results)
            # Composite score out of 100
            composite = (
                0.25 * (route_acc * 100)
                + 0.25 * (avg_recall * 100)
                + 0.25 * ((avg_faith / 5.0) * 100)
                + 0.25 * ((avg_rel / 5.0) * 100)
            )
            summary = {
                "route_accuracy_pct": round(route_acc * 100, 1),
                "fact_recall_pct": round(avg_recall * 100, 1),
                "citation_coverage_pct": round(cite_cov * 100, 1),
                "avg_faithfulness": round(avg_faith, 2),
                "avg_relevancy": round(avg_rel, 2),
                "avg_context_precision": round(avg_ctx, 2),
                "avg_latency_s": round(statistics.mean(latencies), 2),
                "p95_latency_s": round(p95(latencies), 2),
                "avg_kb_chunks": round(statistics.mean(r["kb_chunks"] for r in case_results), 2),
                "retry_rate_pct": round(retry_rate * 100, 1),
                "composite_score": round(composite, 1),
            }
        else:
            summary = {"error": config_error or "No cases completed"}

        all_runs.append({"config": cfg, "summary": summary, "cases": case_results})

    out = {"cases_count": len(EVAL_CASES), "runs": all_runs}
    Path("evaluation_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    write_markdown_report(out)
    return out


def write_markdown_report(results: dict[str, Any]) -> None:
    lines = [
        "# Agentic RAG Multi-Parameter Evaluation Report",
        "",
        f"Evaluated **{results['cases_count']} test queries** across Private KB retrieval, multi-section runbook synthesis, direct conversational routing, external web fallback, and out-of-scope abstention.",
        "",
        "## Parameter Comparison Summary",
        "",
        "| Config | Model | top_k | Temp | Max Retries | Route Acc | Fact Recall | Citation Cov | Faithfulness (/5) | Relevancy (/5) | Context Prec (/5) | Avg Latency (s) | P95 Latency (s) | Composite (/100) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for run in results["runs"]:
        c = run["config"]
        s = run["summary"]
        if "error" in s:
            lines.append(f"| `{c['name']}` | `{c['model']}` | {c['top_k']} | {c['temperature']} | {c['max_retries']} | ERR | ERR | ERR | ERR | ERR | ERR | ERR | ERR | {s['error']} |")
        else:
            lines.append(
                f"| `{c['name']}` | `{c['model']}` | {c['top_k']} | {c['temperature']} | {c['max_retries']} | "
                f"{s['route_accuracy_pct']}% | {s['fact_recall_pct']}% | {s['citation_coverage_pct']}% | "
                f"{s['avg_faithfulness']} | {s['avg_relevancy']} | {s['avg_context_precision']} | "
                f"{s['avg_latency_s']}s | {s['p95_latency_s']}s | **{s['composite_score']}** |"
            )

    lines.extend(["", "## Per-Query Breakdown (Baseline vs Low-K)", ""])
    for run in results["runs"]:
        c = run["config"]
        lines.append(f"### `{c['name']}` (`model={c['model']}`, `top_k={c['top_k']}`, `temp={c['temperature']}`, `max_retries={c['max_retries']}`)")
        if "error" in run["summary"]:
            lines.append(f"- Error: `{run['summary']['error']}`\n")
            continue
        lines.append("| Case | Expected | Actual | Recall | Faith | Rel | Ctx Prec | Latency |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for r in run["cases"]:
            rec = f"{r['fact_recall']*100:.0f}%" if r["fact_recall"] is not None else "N/A"
            lines.append(
                f"| `{r['case_id']}` | `{r['expected_source']}` | `{r['actual_source']}` | {rec} | "
                f"{r['faithfulness']}/5 | {r['relevancy']}/5 | {r['context_precision']}/5 | {r['latency_s']}s |"
            )
        lines.append("")

    Path("evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_evaluation()
    print("\nSaved evaluation_results.json and evaluation_report.md")
