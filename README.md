# Advanced RAG – Module 4
Baseline keyword retrieval (BM25) vs 3 improvement iterations, with automated evaluation.
Full research setup, measurements and conclusions: see **REPORT.md**.

**Result:** dense embeddings improved MRR@10 by **+43.1%** (95% CI +33.5% .. +53.7%) vs baseline.

## Run (Windows PowerShell)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python evaluate.py --all
```
Demo (compares baseline vs improved search on one question):
```
python rag.py "Is it better to pay off my mortgage early or invest?"
```
Evaluate a single iteration: `python evaluate.py --system dense`, then `python evaluate.py --compare`.

## Use your own data
Put `corpus.jsonl`, `queries.jsonl` and `qrels/test.tsv` (BEIR format) in a folder, then run
`$env:RAG_DATA="C:\path\to\folder"` before the commands above.