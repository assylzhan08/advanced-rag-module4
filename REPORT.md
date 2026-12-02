# Advanced RAG: Improving the Retrieval Subsystem

**Author:** Assylzhan Toktassyn (assylzhan_toktassyn@epam.com)

## 1. Kick-off: system and business context
**System:** a question-answering assistant for personal-finance questions. Pipeline:
`user question -> retriever (top-k docs) -> LLM prompt -> answer`.
The LLM can only be as good as the context it receives: if the right document is not in the
top-k, the answer is wrong or hallucinated. Retrieval is therefore the bottleneck to improve.

**Dataset:** FiQA-2018 (BEIR benchmark): real user questions from a finance Q&A forum with
human-labelled relevant answers. Test split: 648 questions. The search index contains all relevant
documents plus 8,000 random distractors (seed 42), about 10k documents in total.

## 2. Metrics
| Role | Metric | Why it is valuable |
|---|---|---|
| **Primary** | **MRR@10** | Rewards putting the correct document *first*. Higher rank = it surely fits the LLM context window, fewer tokens and less noise, so the answer is more accurate. |
| Secondary | **Hit@5** | Share of questions where at least one correct document is in the 5 chunks sent to the LLM. Directly bounds answer correctness. |
| Supporting | Hit@1/3/10, nDCG@10 | Behaviour at different context budgets. |
| Guardrail | p50/p95 latency (CPU) | User experience: p95 must stay < 500 ms. |

Answer-level metrics (faithfulness, etc.) need an LLM judge. They are out of scope; retrieval
metrics with ground-truth labels are deterministic and reproducible.

## 3. Test environment and operating conditions
- `evaluate.py` runs every system on the same 648 questions under:
  - **clean** questions (as asked by users);
  - **typos**: ~20% of words get an adjacent-character swap (seeded, reproducible), to simulate real user input;
  - **context budgets** k = 1, 3, 5, 10 (Hit@k).
- Each run saves `results/<system>.json` and **adds** a section to this report.
- **Fluctuation:** the pipeline is deterministic (identical re-runs give identical numbers), so the
  variability comes from *which questions are sampled*. We use a **paired bootstrap** (2,000 resamples
  of the questions) to compute a 95% confidence interval of the relative gain.
- **Success criterion:** MRR@10 (clean) improves by **≥ +30%** vs baseline and the CI lower bound is > 0.

## 4. Hypothesis and enhancement plan
Users write "how do I get rid of my debt faster" while answers say "repay the loan early".
Keyword FTS needs exact word overlap, so it misses these (**vocabulary mismatch**). The plan:
1. **Iteration 1:** dense semantic embeddings (meaning-based matching).
2. **Iteration 2:** hybrid BM25 + dense via Reciprocal Rank Fusion (keeps exact rare terms such as tickers and "401k").
3. **Iteration 3:** cross-encoder re-ranking of the top-30 (joint query-document reading, targets rank position = MRR).

The best iteration is chosen by MRR@10, with latency as a guardrail.

## 5. Measurements log (added automatically by `evaluate.py`)
### Iteration 0 - Baseline: BM25 keyword search (simple FTS)
*Run: 2026-12-02T20:22:46 | system=`bm25` | 648 queries | 9706 docs*

**Why this step:** Reference point. Keyword FTS is the original retrieval of the system; it fails when users phrase questions differently from the documents (vocabulary mismatch).

| Metric | clean | typos |
|---|---|---|
| hit@1 | 0.343 | 0.292 |
| hit@3 | 0.500 | 0.457 |
| hit@5 | 0.574 | 0.522 |
| hit@10 | 0.650 | 0.594 |
| **mrr@10** (primary) | 0.439 | 0.389 |
| ndcg@10 | 0.366 | 0.323 |
| latency_p50_ms | 23.9 | 17.6 |
| latency_p95_ms | 52.1 | 35.4 |

**Milestone:** baseline fixed. Target: mrr@10 >= 0.571 (+30%) on clean queries.

### Iteration 1 - Dense semantic embeddings (all-MiniLM-L6-v2)
*Run: 2026-12-02T20:27:19 | system=`dense` | 648 queries | 9706 docs*

**Why this step:** Baseline analysis shows the main failure is vocabulary mismatch. Sentence embeddings match by meaning, not exact words, and subword tokens make them more tolerant to typos.

| Metric | clean | typos |
|---|---|---|
| hit@1 | 0.535 | 0.438 |
| hit@3 | 0.691 | 0.591 |
| hit@5 | 0.752 | 0.653 |
| hit@10 | 0.823 | 0.735 |
| **mrr@10** (primary) | 0.629 | 0.534 |
| ndcg@10 | 0.543 | 0.455 |
| latency_p50_ms | 11.2 | 13.1 |
| latency_p95_ms | 14.8 | 23.4 |

**Milestone:** mrr@10 (clean) 0.439 -> 0.629 = **+43.1%** vs baseline (95% bootstrap CI +33.5% .. +53.7%); typos condition: +37.0%. Target REACHED.

### Iteration 2 - Hybrid BM25 + dense (Reciprocal Rank Fusion)
*Run: 2026-12-02T20:27:37 | system=`hybrid` | 648 queries | 9706 docs*

**Why this step:** Dense search can miss exact rare terms (tickers, '401k', 'IRA', form names) that BM25 catches. RRF fuses both rankings without score calibration.

| Metric | clean | typos |
|---|---|---|
| hit@1 | 0.488 | 0.427 |
| hit@3 | 0.660 | 0.602 |
| hit@5 | 0.713 | 0.653 |
| hit@10 | 0.785 | 0.741 |
| **mrr@10** (primary) | 0.583 | 0.528 |
| ndcg@10 | 0.501 | 0.448 |
| latency_p50_ms | 40.4 | 42.9 |
| latency_p95_ms | 67.0 | 69.6 |

**Milestone:** mrr@10 (clean) 0.439 -> 0.583 = **+32.8%** vs baseline (95% bootstrap CI +26.6% .. +39.9%); typos condition: +35.5%. Target REACHED.
Vs previous iteration (`dense`): -7.2% -> regression - this step hurts the primary metric.

### Iteration 3 - Hybrid + cross-encoder re-ranking
*Run: 2026-12-02T21:55:49 | system=`hybrid_rerank` | 648 queries | 9706 docs*

**Why this step:** First-stage retrievers score query and document independently. A cross-encoder reads them jointly and re-orders the top-30 candidates, targeting rank position (MRR).

| Metric | clean | typos |
|---|---|---|
| hit@1 | 0.509 | 0.446 |
| hit@3 | 0.667 | 0.619 |
| hit@5 | 0.722 | 0.677 |
| hit@10 | 0.802 | 0.748 |
| **mrr@10** (primary) | 0.605 | 0.547 |
| ndcg@10 | 0.523 | 0.468 |
| latency_p50_ms | 913.2 | 864.2 |
| latency_p95_ms | 1083.8 | 1049.8 |

**Milestone:** mrr@10 (clean) 0.439 -> 0.605 = **+37.7%** vs baseline (95% bootstrap CI +29.9% .. +46.4%); typos condition: +40.5%. Target REACHED.
Vs previous iteration (`hybrid`): +3.7% -> meaningful improvement.

## Final comparison
*Generated: 2026-12-02T22:15:36*

| Iteration | MRR@10 clean | Hit@5 clean | nDCG@10 clean | MRR@10 typos | p95 latency, ms | Δ MRR@10 vs baseline | 95% CI |
|---|---|---|---|---|---|---|---|
| Iteration 0 - Baseline: BM25 keyword search (simple FTS) | 0.439 | 0.574 | 0.366 | 0.389 | 52.1 | — | — |
| Iteration 1 - Dense semantic embeddings (all-MiniLM-L6-v2) | 0.629 | 0.752 | 0.543 | 0.534 | 14.8 | +43.1% | [+33.5%, +53.7%] |
| Iteration 2 - Hybrid BM25 + dense (Reciprocal Rank Fusion) | 0.583 | 0.713 | 0.501 | 0.528 | 67.0 | +32.8% | [+26.6%, +39.9%] |
| Iteration 3 - Hybrid + cross-encoder re-ranking | 0.605 | 0.722 | 0.523 | 0.547 | 1083.8 | +37.7% | [+29.9%, +46.4%] |
1
**Best system:** Iteration 1 - Dense semantic embeddings (all-MiniLM-L6-v2) - mrr@10 **+43.1%** vs baseline (95% CI +33.5% .. +53.7%).
**Latency trade-off:** p95 14.8 ms vs baseline 52.1 ms (guardrail: < 500 ms on CPU).
**Acceptance (>= +30% on the primary metric, beyond fluctuation): PASSED.**
Even the lower bound of the 95% CI is above +30%, so the gain is clearly beyond normal fluctuation.

## 6. Conclusions and analysis

| Iteration | MRR@10 clean | Δ vs baseline | MRR@10 typos | Drop under typos | p95 latency |
|---|---|---|---|---|---|
| v0 BM25 (baseline) | 0.439 | — | 0.389 | −11.4% | 52.1 ms |
| **v1 Dense** | **0.629** | **+43.1%** | 0.534 | −15.1% | **14.8 ms** |
| v2 Hybrid (RRF) | 0.583 | +32.8% | 0.528 | −9.4% | — |
| v3 Hybrid + re-rank | 0.605 | +37.8% | 0.547 | −9.6% | 1083.8 ms |

**Selected system: Iteration 1 (dense embeddings).** It is the best on the primary metric (+43.1%,
95% CI +33.5% .. +53.7%, so the lower bound is still above the +30% target). It is also 3.5× faster
than the baseline at p95, so it improves quality without hurting the user experience.

**Why Iteration 2 (hybrid) did not help (−7% vs v1):** RRF gives equal weight to both retrievers.
BM25 is much weaker on this dataset (vocabulary mismatch), so its wrong documents get boosted into
the top ranks and push correct dense results down. Fusion only helps when both retrievers are of
similar quality, or when the weaker one gets a lower weight.

**Why Iteration 3 (re-ranking) did not beat v1 (−3.8% vs v1, +3.8% vs v2):**
1. It re-ranks candidates from the hybrid retriever, which is a weaker candidate pool than dense alone.
2. The cross-encoder (`ms-marco-MiniLM-L-6-v2`) was trained on web search queries, not finance forum
   answers (domain mismatch).
3. Documents are cut to 256 tokens, and long FiQA answers lose part of their content.
4. Its p95 latency of 1083.8 ms breaks the 500 ms guardrail on CPU.
On the positive side, v3 is the most robust to typos (best MRR@10 under typos: 0.547, smallest drop).

**Hypothesis check:** vocabulary mismatch was confirmed as the main failure of keyword FTS (+43%
from semantic matching). The idea that dense search is more typo-tolerant was only partly confirmed:
dense stays far ahead under typos (+37.3% vs BM25 with typos), but its relative drop (−15.1%) is
larger than BM25's (−11.4%).

**Possible next iterations:** re-rank dense-only candidates; weighted RRF (e.g. 0.3 BM25 / 0.7 dense);
a finance-tuned or larger embedding model; spelling correction of queries before retrieval.

