# backend/app/services/matcher.py
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import os
import pickle
from typing import List, Dict, Tuple

MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384  # embedding size for the model above
EMBED_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "models", "embeddings.pkl")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "models", "faiss.index")

# load model once
_model = None
_index = None
_resume_meta: List[Dict] = []  # list of dicts {id, filename, detected_name, text_preview, ...}

def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def embed_texts(texts: List[str]) -> np.ndarray:
    model = get_model()
    embs = model.encode(texts, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
    return embs  # normalized embeddings (for cosine via inner product)

def build_index(embeddings: np.ndarray):
    global _index
    dim = embeddings.shape[1]
    # use Inner Product on normalized vectors -> cosine similarity
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    _index = index
    return index

def save_index(embeddings: np.ndarray, metadata: List[Dict]):
    # persist embeddings and metadata to disk
    os.makedirs(os.path.dirname(EMBED_PATH), exist_ok=True)
    with open(EMBED_PATH, "wb") as f:
        pickle.dump({"embeddings": embeddings, "meta": metadata}, f)
    # build and save faiss index
    idx = build_index(embeddings)
    faiss.write_index(idx, INDEX_PATH)

def load_index() -> Tuple[faiss.Index, List[Dict], np.ndarray]:
    global _index, _resume_meta
    if _index is not None and _resume_meta:
        return _index, _resume_meta
    if os.path.exists(EMBED_PATH) and os.path.exists(INDEX_PATH):
        with open(EMBED_PATH, "rb") as f:
            d = pickle.load(f)
            embeddings = d["embeddings"]
            _resume_meta = d["meta"]
        idx = faiss.read_index(INDEX_PATH)
        _index = idx
        return idx, _resume_meta
    # nothing saved yet
    return None, []

def index_resumes(resume_records: List[Dict]):
    """
    resume_records: list of dicts, each must include:
      - id (unique int or str)
      - filename
      - text (the full text or a representative text)
      - detected_name (optional)
    This function computes embeddings, persists them and builds the FAISS index.
    """
    texts = [r["text"] for r in resume_records]
    embs = embed_texts(texts)
    save_index(embs, resume_records)
    return {"count": len(resume_records)}

def match_job_description(jd_text: str, top_k: int = 5) -> List[Dict]:
    idx, meta = load_index()
    if not idx:
        return []
    q_emb = embed_texts([jd_text])  # shape (1, dim)
    D, I = idx.search(q_emb, top_k)  # D: scores, I: indices
    results = []
    for score, i in zip(D[0], I[0]):
        if i < 0 or i >= len(meta):
            continue
        m = meta[i].copy()
        m["score"] = float(score)  # higher = more similar (cosine)
        results.append(m)
    return results
