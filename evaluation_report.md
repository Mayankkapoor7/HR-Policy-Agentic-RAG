# Agentic RAG Multi-Parameter Evaluation Report

Evaluated **8 test queries** across Private KB retrieval, multi-section runbook synthesis, direct conversational routing, external web fallback, and out-of-scope abstention.

## Parameter Comparison Summary

| Config | Model | top_k | Temp | Max Retries | Route Acc | Fact Recall | Citation Cov | Faithfulness (/5) | Relevancy (/5) | Context Prec (/5) | Avg Latency (s) | P95 Latency (s) | Composite (/100) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_k4_t0_r1` | `gpt-4o-mini` | 4 | 0.0 | 1 | 100.0% | 100.0% | 100.0% | 5 | 5 | 5 | 6.79s | 14.5s | **100.0** |
| `low_k1_t0_r1` | `gpt-4o-mini` | 1 | 0.0 | 1 | 87.5% | 83.3% | 100.0% | 4.75 | 4.88 | 4.75 | 5.01s | 9.07s | **90.8** |
| `high_k6_t0_r1` | `gpt-4o-mini` | 6 | 0.0 | 1 | 100.0% | 100.0% | 100.0% | 5 | 5 | 5 | 4.92s | 11.75s | **100.0** |
| `temp05_k4_t05_r1` | `gpt-4o-mini` | 4 | 0.5 | 1 | 100.0% | 100.0% | 100.0% | 5 | 5 | 5 | 4.48s | 10.13s | **100.0** |
| `noretry_k4_t0_r0` | `gpt-4o-mini` | 4 | 0.0 | 0 | 100.0% | 100.0% | 100.0% | 5 | 5 | 5 | 3.45s | 4.97s | **100.0** |
| `gpt4o_k4_t0_r1` | `gpt-4o` | 4 | 0.0 | 1 | 100.0% | 100.0% | 100.0% | 5 | 5 | 5 | 4.25s | 9.18s | **100.0** |

## Per-Query Breakdown (Baseline vs Low-K)

### `baseline_k4_t0_r1` (`model=gpt-4o-mini`, `top_k=4`, `temp=0.0`, `max_retries=1`)
| Case | Expected | Actual | Recall | Faith | Rel | Ctx Prec | Latency |
|---|---|---|---:|---:|---:|---:|---:|
| `kb_annual_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 14.497s |
| `kb_remote_work` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 4.063s |
| `kb_payroll_reporting` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 4.4s |
| `kb_cross_runbook` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 4.925s |
| `kb_sick_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.467s |
| `direct_greeting` | `direct` | `direct` | N/A | 5/5 | 5/5 | 5/5 | 1.993s |
| `web_statutory_maternity` | `web_search` | `web_search` | 100% | 5/5 | 5/5 | 5/5 | 8.117s |
| `oos_confidential_bonus` | `insufficient_evidence` | `insufficient_evidence` | N/A | 5/5 | 5/5 | 5/5 | 12.894s |

### `low_k1_t0_r1` (`model=gpt-4o-mini`, `top_k=1`, `temp=0.0`, `max_retries=1`)
| Case | Expected | Actual | Recall | Faith | Rel | Ctx Prec | Latency |
|---|---|---|---:|---:|---:|---:|---:|
| `kb_annual_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.883s |
| `kb_remote_work` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.511s |
| `kb_payroll_reporting` | `private_kb` | `web_search` | 0% | 3/5 | 4/5 | 3/5 | 7.882s |
| `kb_cross_runbook` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 4.397s |
| `kb_sick_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.848s |
| `direct_greeting` | `direct` | `direct` | N/A | 5/5 | 5/5 | 5/5 | 1.552s |
| `web_statutory_maternity` | `web_search` | `web_search` | 100% | 5/5 | 5/5 | 5/5 | 5.953s |
| `oos_confidential_bonus` | `insufficient_evidence` | `insufficient_evidence` | N/A | 5/5 | 5/5 | 5/5 | 9.066s |

### `high_k6_t0_r1` (`model=gpt-4o-mini`, `top_k=6`, `temp=0.0`, `max_retries=1`)
| Case | Expected | Actual | Recall | Faith | Rel | Ctx Prec | Latency |
|---|---|---|---:|---:|---:|---:|---:|
| `kb_annual_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.586s |
| `kb_remote_work` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 4.156s |
| `kb_payroll_reporting` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.275s |
| `kb_cross_runbook` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 4.091s |
| `kb_sick_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 5.278s |
| `direct_greeting` | `direct` | `direct` | N/A | 5/5 | 5/5 | 5/5 | 1.839s |
| `web_statutory_maternity` | `web_search` | `web_search` | 100% | 5/5 | 5/5 | 5/5 | 5.346s |
| `oos_confidential_bonus` | `insufficient_evidence` | `insufficient_evidence` | N/A | 5/5 | 5/5 | 5/5 | 11.751s |

### `temp05_k4_t05_r1` (`model=gpt-4o-mini`, `top_k=4`, `temp=0.5`, `max_retries=1`)
| Case | Expected | Actual | Recall | Faith | Rel | Ctx Prec | Latency |
|---|---|---|---:|---:|---:|---:|---:|
| `kb_annual_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 4.098s |
| `kb_remote_work` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.399s |
| `kb_payroll_reporting` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.933s |
| `kb_cross_runbook` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 4.25s |
| `kb_sick_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.599s |
| `direct_greeting` | `direct` | `direct` | N/A | 5/5 | 5/5 | 5/5 | 1.624s |
| `web_statutory_maternity` | `web_search` | `web_search` | 100% | 5/5 | 5/5 | 5/5 | 4.814s |
| `oos_confidential_bonus` | `insufficient_evidence` | `insufficient_evidence` | N/A | 5/5 | 5/5 | 5/5 | 10.128s |

### `noretry_k4_t0_r0` (`model=gpt-4o-mini`, `top_k=4`, `temp=0.0`, `max_retries=0`)
| Case | Expected | Actual | Recall | Faith | Rel | Ctx Prec | Latency |
|---|---|---|---:|---:|---:|---:|---:|
| `kb_annual_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.893s |
| `kb_remote_work` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.444s |
| `kb_payroll_reporting` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.273s |
| `kb_cross_runbook` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.459s |
| `kb_sick_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.384s |
| `direct_greeting` | `direct` | `direct` | N/A | 5/5 | 5/5 | 5/5 | 1.707s |
| `web_statutory_maternity` | `web_search` | `web_search` | 100% | 5/5 | 5/5 | 5/5 | 4.968s |
| `oos_confidential_bonus` | `insufficient_evidence` | `insufficient_evidence` | N/A | 5/5 | 5/5 | 5/5 | 3.503s |

### `gpt4o_k4_t0_r1` (`model=gpt-4o`, `top_k=4`, `temp=0.0`, `max_retries=1`)
| Case | Expected | Actual | Recall | Faith | Rel | Ctx Prec | Latency |
|---|---|---|---:|---:|---:|---:|---:|
| `kb_annual_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.666s |
| `kb_remote_work` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.43s |
| `kb_payroll_reporting` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.204s |
| `kb_cross_runbook` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 5.312s |
| `kb_sick_leave` | `private_kb` | `private_kb` | 100% | 5/5 | 5/5 | 5/5 | 3.177s |
| `direct_greeting` | `direct` | `direct` | N/A | 5/5 | 5/5 | 5/5 | 1.721s |
| `web_statutory_maternity` | `web_search` | `web_search` | 100% | 5/5 | 5/5 | 5/5 | 4.302s |
| `oos_confidential_bonus` | `insufficient_evidence` | `insufficient_evidence` | N/A | 5/5 | 5/5 | 5/5 | 9.177s |
