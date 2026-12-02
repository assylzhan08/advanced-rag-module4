"""Search systems for the Advanced RAG task: baseline + improvements."""
import json, os, random, re, sys, urllib.request, zipfile
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DATA_DIR, CACHE_DIR = Path("data"), Path("cache")
FIQA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
N_DISTRACTORS = int(os.environ.get("N_DISTRACTORS", 8000))  # -1 = full corpus
SEED = 42
SYSTEMS = ["bm25", "dense", "hybrid", "hybrid_rerank"]

STOP = set("a an the and or of to in on for is are was were be been it this that with as at by "
           "from what how why when which who do does did i my me you your can should would".split())
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return [w for w in TOKEN_RE.findall(text.lower()) if w not in STOP]


# ---------------------------------------------------------------- data
def _data_root():
    custom = os.environ.get("RAG_DATA")          # your own data in BEIR format
    if custom:
        return Path(custom)
    root = DATA_DIR / "fiqa"
    if not (root / "corpus.jsonl").exists():
        DATA_DIR.mkdir(exist_ok=True)
        zip_path = DATA_DIR / "fiqa.zip"
        print("Downloading FiQA dataset (~17 MB)...")
        urllib.request.urlretrieve(FIQA_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA_DIR)
    return root


def load_dataset():
    """Returns corpus {doc_id: text}, queries {qid: text}, qrels {qid: set(doc_id)}."""
    root = _data_root()
    qrels = {}
    with open(root / "qrels" / "test.tsv", encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            qid, did, score = line.rstrip("\n").split("\t")
            if int(score) > 0:
                qrels.setdefault(qid, set()).add(did)
    queries = {}
    with open(root / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if q["_id"] in qrels:
                queries[q["_id"]] = q["text"]
    corpus_all = {}
    with open(root / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus_all[d["_id"]] = (d.get("title", "") + " " + d["text"]).strip()
    relevant = set().union(*qrels.values())
    others = sorted(set(corpus_all) - relevant)
    random.Random(SEED).shuffle(others)
    if N_DISTRACTORS >= 0:
        others = others[:N_DISTRACTORS]
    keep = sorted(relevant & set(corpus_all)) + others
    return {i: corpus_all[i] for i in keep}, queries, qrels


# ---------------------------------------------------------------- systems
class BM25Retriever:
    """v0 baseline: classic keyword full-text search."""
    def __init__(self, corpus):
        from rank_bm25 import BM25Okapi
        self.ids = list(corpus)
        self.bm25 = BM25Okapi([tokenize(corpus[i]) for i in self.ids])

    def search(self, query, k=10):
        scores = self.bm25.get_scores(tokenize(query))
        return [self.ids[i] for i in np.argsort(-scores)[:k]]


class DenseRetriever:
    """v1: semantic search with sentence embeddings (cosine similarity)."""
    def __init__(self, corpus, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.ids = list(corpus)
        self.model = SentenceTransformer(model_name, device="cpu")
        cache = CACHE_DIR / f"emb_{model_name.split('/')[-1]}_{len(self.ids)}.npy"
        if cache.exists():
            self.emb = np.load(cache)
        else:
            CACHE_DIR.mkdir(exist_ok=True)
            print("Embedding corpus (one-time, cached)...")
            self.emb = self.model.encode([corpus[i] for i in self.ids], batch_size=64,
                                         normalize_embeddings=True, show_progress_bar=True,
                                         convert_to_numpy=True)
            np.save(cache, self.emb)

    def search(self, query, k=10):
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        return [self.ids[i] for i in np.argsort(-(self.emb @ q))[:k]]


class HybridRetriever:
    """v2: BM25 + dense fused with Reciprocal Rank Fusion (RRF)."""
    def __init__(self, bm25, dense, depth=50, k_rrf=60):
        self.parts, self.depth, self.k_rrf = (bm25, dense), depth, k_rrf

    def search(self, query, k=10):
        scores = {}
        for r in self.parts:
            for rank, d in enumerate(r.search(query, self.depth)):
                scores[d] = scores.get(d, 0.0) + 1.0 / (self.k_rrf + rank + 1)
        return sorted(scores, key=scores.get, reverse=True)[:k]


class RerankRetriever:
    """v3: hybrid candidates re-ranked by a cross-encoder (reads query + doc together)."""
    def __init__(self, first_stage, corpus, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", depth=30):
        from sentence_transformers import CrossEncoder
        self.first, self.corpus, self.depth = first_stage, corpus, depth
        self.ce = CrossEncoder(model_name, device="cpu", max_length=256)

    def search(self, query, k=10):
        cands = self.first.search(query, self.depth)
        scores = self.ce.predict([(query, self.corpus[d]) for d in cands],
                                 batch_size=32, show_progress_bar=False)
        return [cands[i] for i in np.argsort(-scores)[:k]]


_built = {}
def build_system(name, corpus):
    if name not in _built:
        if name == "bm25":
            _built[name] = BM25Retriever(corpus)
        elif name == "dense":
            _built[name] = DenseRetriever(corpus)
        elif name == "hybrid":
            _built[name] = HybridRetriever(build_system("bm25", corpus), build_system("dense", corpus))
        elif name == "hybrid_rerank":
            _built[name] = RerankRetriever(build_system("hybrid", corpus), corpus)
        else:
            raise ValueError(f"Unknown system: {name}")
    return _built[name]


# ---------------------------------------------------------------- demo (for the video)
if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    question = " ".join(sys.argv[1:]) or "Is it better to pay off my mortgage early or invest?"
    corpus, _, _ = load_dataset()
    print(f"\nQuestion: {question}")
    for name in ("bm25", "hybrid_rerank"):
        print(f"\n=== {name} - top 3 ===")
        for i, d in enumerate(build_system(name, corpus).search(question, k=3), 1):
            print(f"{i}. [doc {d}] {corpus[d][:220].replace(chr(10), ' ')}...")