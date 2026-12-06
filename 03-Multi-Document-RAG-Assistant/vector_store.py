# vector_store.py
import re
import json
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

model = SentenceTransformer("all-MiniLM-L6-v2")
def tokenize(text):
    return re.findall(r"\w+", text.lower())

def build_bm25(chunks):
    return BM25Okapi([tokenize(c["text"]) for c in chunks])

def embed_texts(texts):
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 100).astype("float32")

def build_index(chunks):
    vectors = embed_texts([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

def save_index(index, chunks, path="index"):
    faiss.write_index(index, f"{path}.faiss")
    Path(f"{path}.json").write_text(json.dumps(chunks))

def load_index(path="index"):
    index = faiss.read_index(f"{path}.faiss")
    chunks = json.loads(Path(f"{path}.json").read_text())
    assert index.ntotal == len(chunks)
    return index, chunks

def search(index, chunks, bm25, query, k=8, years=None):
    scores, ids = index.search(embed_texts([query]), index.ntotal)
    dense_score = {int(i): float(s) for s, i in zip(scores[0], ids[0]) if i >= 0}
    allowed = [i for i in dense_score if years is None or chunks[i]["fiscal_year"] in years]
    sparse_scores = bm25.get_scores(tokenize(query))
    dense_rank = allowed
    sparse_rank = sorted(allowed, key=lambda i: -sparse_scores[i])
    fused = {}
    for ranking in (dense_rank, sparse_rank):
        for rank, i in enumerate(ranking):
            fused[i] = fused.get(i, 0) + 1 / (60 + rank)
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    return [{**chunks[i], "score": dense_score[i]} for i in top]

def retrieve(index, chunks, bm25, query, k=16):
    years = sorted({int(y) for y in re.findall(r"20\d\d", query)})
    if not years:
        return search(index, chunks, bm25, query, k)
    clean_query = re.sub(r"(?:fy\s?)?20\d\d", "", query, flags=re.I)
    return [r for y in years for r in search(index, chunks, bm25, clean_query, k=max(8, k // len(years)), years=[y])]