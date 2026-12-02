"""Automated evaluation: runs a search system under several operating conditions,
saves results/<system>.json and adds a section to REPORT.md."""
import argparse, json, random, time
from datetime import datetime
from pathlib import Path
import numpy as np
from tqdm import tqdm
from rag import load_dataset, build_system, SYSTEMS

REPORT, RESULTS = Path("REPORT.md"), Path("results")
KS = (1, 3, 5, 10)
METRICS = [f"hit@{k}" for k in KS] + ["mrr@10", "ndcg@10"]
PRIMARY = "mrr@10"
CONDITIONS = ("clean", "typos")
BASELINE = "bm25"
TARGET = 30.0  # % relative gain required

LABELS = {
    "bm25": "Iteration 0 - Baseline: BM25 keyword search (simple FTS)",
    "dense": "Iteration 1 - Dense semantic embeddings (all-MiniLM-L6-v2)",
    "hybrid": "Iteration 2 - Hybrid BM25 + dense (Reciprocal Rank Fusion)",
    "hybrid_rerank": "Iteration 3 - Hybrid + cross-encoder re-ranking",
}
RATIONALE = {
    "bm25": "Reference point. Keyword FTS is the original retrieval of the system; it fails when "
            "users phrase questions differently from the documents (vocabulary mismatch).",
    "dense": "Baseline analysis shows the main failure is vocabulary mismatch. Sentence embeddings match "
             "by meaning, not exact words, and subword tokens make them more tolerant to typos.",
    "hybrid": "Dense search can miss exact rare terms (tickers, '401k', 'IRA', form names) that BM25 catches. "
              "RRF fuses both rankings without score calibration.",
    "hybrid_rerank": "First-stage retrievers score query and document independently. A cross-encoder reads "
                     "them jointly and re-orders the top-30 candidates, targeting rank position (MRR).",
}


def add_typos(text, seed, rate=0.2):
    """Deterministic noise: swap two adjacent chars in ~20% of words longer than 3 chars."""
    rng, out = random.Random(seed), []
    for w in text.split():
        if len(w) > 3 and rng.random() < rate:
            i = rng.randrange(len(w) - 1)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        out.append(w)
    return " ".join(out)


def score_query(ranked, rel):
    m = {f"hit@{k}": float(any(d in rel for d in ranked[:k])) for k in KS}
    m["mrr@10"] = next((1 / (i + 1) for i, d in enumerate(ranked[:10]) if d in rel), 0.0)
    dcg = sum(1 / np.log2(i + 2) for i, d in enumerate(ranked[:10]) if d in rel)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel), 10)))
    m["ndcg@10"] = dcg / idcg
    return m


def run_condition(system, queries, qrels, condition):
    per_q, lat = {}, []
    for qid, text in tqdm(queries.items(), desc=condition):
        q = add_typos(text, seed=qid) if condition == "typos" else text
        t0 = time.perf_counter()
        ranked = system.search(q, k=10)
        lat.append((time.perf_counter() - t0) * 1000)
        per_q[qid] = score_query(ranked, qrels[qid])
    agg = {m: float(np.mean([v[m] for v in per_q.values()])) for m in METRICS}
    agg["latency_p50_ms"] = float(np.percentile(lat, 50))
    agg["latency_p95_ms"] = float(np.percentile(lat, 95))
    return agg, {qid: v[PRIMARY] for qid, v in per_q.items()}


def paired_bootstrap(base, new, n=2000, seed=0):
    """95% CI of relative gain (%) of `new` over `base`, resampling the same queries."""
    qids = sorted(base)
    b, x = np.array([base[q] for q in qids]), np.array([new[q] for q in qids])
    idx = np.random.default_rng(seed).integers(0, len(qids), (n, len(qids)))
    rel = (x[idx].mean(1) - b[idx].mean(1)) / b[idx].mean(1) * 100
    return float(np.percentile(rel, 2.5)), float(np.percentile(rel, 97.5))


def gain(new, base):
    return (new - base) / base * 100 if base else float("nan")


def load_result(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def append(lines):
    with open(REPORT, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def fmt(metric, v):
    return f"{v:.1f}" if "latency" in metric else f"{v:.3f}"


def append_run_section(res):
    name = res["system"]
    lines = [f"\n### {res['label']}",
             f"*Run: {res['timestamp']} | system=`{name}` | {res['n_queries']} queries | {res['n_docs']} docs*\n",
             f"**Why this step:** {RATIONALE[name]}\n",
             "| Metric | " + " | ".join(CONDITIONS) + " |",
             "|---|" + "---|" * len(CONDITIONS)]
    for m in METRICS + ["latency_p50_ms", "latency_p95_ms"]:
        mark = f"**{m}** (primary)" if m == PRIMARY else m
        lines.append(f"| {mark} | " + " | ".join(fmt(m, res["conditions"][c]["metrics"][m]) for c in CONDITIONS) + " |")

    base = load_result(BASELINE)
    if name == BASELINE:
        b = res["conditions"]["clean"]["metrics"][PRIMARY]
        lines.append(f"\n**Milestone:** baseline fixed. Target: {PRIMARY} >= {b * 1.3:.3f} (+{TARGET:.0f}%) on clean queries.")
    elif base:
        bc, nc = base["conditions"]["clean"], res["conditions"]["clean"]
        g = gain(nc["metrics"][PRIMARY], bc["metrics"][PRIMARY])
        lo, hi = paired_bootstrap(bc["per_query_primary"], nc["per_query_primary"])
        gt = gain(res["conditions"]["typos"]["metrics"][PRIMARY], base["conditions"]["typos"]["metrics"][PRIMARY])
        ok = g >= TARGET and lo > 0
        lines.append(f"\n**Milestone:** {PRIMARY} (clean) {bc['metrics'][PRIMARY]:.3f} -> {nc['metrics'][PRIMARY]:.3f} = "
                     f"**{g:+.1f}%** vs baseline (95% bootstrap CI {lo:+.1f}% .. {hi:+.1f}%); "
                     f"typos condition: {gt:+.1f}%. Target {'REACHED' if ok else 'NOT reached'}.")
        prev_name = SYSTEMS[SYSTEMS.index(name) - 1]
        prev = load_result(prev_name)
        if prev and prev_name != BASELINE:
            gp = gain(nc["metrics"][PRIMARY], prev["conditions"]["clean"]["metrics"][PRIMARY])
            verdict = ("meaningful improvement" if gp > 3 else
                       "no meaningful gain - within noise; extra complexity not justified by quality" if gp > -3 else
                       "regression - this step hurts the primary metric")
            lines.append(f"Vs previous iteration (`{prev_name}`): {gp:+.1f}% -> {verdict}.")
    append(lines)


def evaluate_system(name, corpus, queries, qrels):
    print(f"[{name}] building index...")
    system = build_system(name, corpus)
    res = {"system": name, "label": LABELS[name], "timestamp": datetime.now().isoformat(timespec="seconds"),
           "n_queries": len(queries), "n_docs": len(corpus), "conditions": {}}
    for cond in CONDITIONS:
        print(f"[{name}] condition '{cond}' on {len(queries)} queries...")
        agg, per_q = run_condition(system, queries, qrels, cond)
        res["conditions"][cond] = {"metrics": agg, "per_query_primary": per_q}
        print(f"[{name}] {cond}: {PRIMARY}={agg[PRIMARY]:.3f} hit@5={agg['hit@5']:.3f}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    append_run_section(res)


def compare():
    base = load_result(BASELINE)
    if not base:
        raise SystemExit("Run the baseline first: python evaluate.py --system bm25")
    lines = ["\n## Final comparison",
             f"*Generated: {datetime.now().isoformat(timespec='seconds')}*\n",
             "| Iteration | MRR@10 clean | Hit@5 clean | nDCG@10 clean | MRR@10 typos | p95 latency, ms | Δ MRR@10 vs baseline | 95% CI |",
             "|---|---|---|---|---|---|---|---|"]
    best = None
    for r in filter(None, (load_result(s) for s in SYSTEMS)):
        c, t = r["conditions"]["clean"], r["conditions"]["typos"]
        if r["system"] == BASELINE:
            g_s = ci_s = "—"
        else:
            g = gain(c["metrics"][PRIMARY], base["conditions"]["clean"]["metrics"][PRIMARY])
            lo, hi = paired_bootstrap(base["conditions"]["clean"]["per_query_primary"], c["per_query_primary"])
            g_s, ci_s = f"{g:+.1f}%", f"[{lo:+.1f}%, {hi:+.1f}%]"
            if best is None or g > best[1]:
                best = (r, g, lo, hi)
        m = c["metrics"]
        lines.append(f"| {r['label']} | {m['mrr@10']:.3f} | {m['hit@5']:.3f} | {m['ndcg@10']:.3f} | "
                     f"{t['metrics']['mrr@10']:.3f} | {m['latency_p95_ms']:.1f} | {g_s} | {ci_s} |")
    if best:
        r, g, lo, hi = best
        ok = g >= TARGET and lo > 0
        lines += ["",
                  f"**Best system:** {r['label']} - {PRIMARY} **{g:+.1f}%** vs baseline (95% CI {lo:+.1f}% .. {hi:+.1f}%).",
                  f"**Latency trade-off:** p95 {r['conditions']['clean']['metrics']['latency_p95_ms']:.1f} ms vs baseline "
                  f"{base['conditions']['clean']['metrics']['latency_p95_ms']:.1f} ms (guardrail: < 500 ms on CPU).",
                  f"**Acceptance (>= +{TARGET:.0f}% on the primary metric, beyond fluctuation): {'PASSED' if ok else 'NOT PASSED'}.**"]
        if lo >= TARGET:
            lines.append("Even the lower bound of the 95% CI is above +30%, so the gain is clearly beyond normal fluctuation.")
    append(lines)
    print("Comparison appended to REPORT.md")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--system", choices=SYSTEMS, help="evaluate one system")
    g.add_argument("--all", action="store_true", help="evaluate all iterations + comparison")
    g.add_argument("--compare", action="store_true", help="only append the comparison table")
    a = ap.parse_args()
    if a.compare:
        return compare()
    corpus, queries, qrels = load_dataset()
    print(f"Loaded {len(corpus)} docs, {len(queries)} test queries")
    for s in (SYSTEMS if a.all else [a.system]):
        evaluate_system(s, corpus, queries, qrels)
    if a.all:
        compare()


if __name__ == "__main__":
    main()