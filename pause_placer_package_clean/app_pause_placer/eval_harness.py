"""
Evaluation harness for APP: toy Needle-in-a-Haystack simulation
with graded relevance scoring (1–10).
"""
import random
import numpy as np
from sentence_transformers import SentenceTransformer, util

# Load once at import
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def build_haystack(seed_paragraphs, target_tokens=2000):
    paras = list(seed_paragraphs)
    while sum(len(p.split()) for p in paras) < target_tokens:
        paras.extend(seed_paragraphs)
    return paras

def insert_needle(paragraphs, needle, position=None):
    idx = position if position is not None else random.randrange(len(paragraphs))
    paragraphs = list(paragraphs)
    paragraphs[idx] = paragraphs[idx] + " " + needle
    return paragraphs, idx

def fixed_paragraph_pauses(paragraphs, pause_token="<PAUSE>"):
    out = []
    for p in paragraphs:
        out.append(p)
        out.append(pause_token)
    return out

def score_retrieval(visible_text, needle):
    """
    Compute graded relevance score (1–10) between visible_text and needle.
    Uses cosine similarity with a SentenceTransformer.
    """
    if not visible_text.strip():
        return 1  # completely unrelated

    emb_text = embedder.encode(visible_text, convert_to_tensor=True, normalize_embeddings=True)
    emb_needle = embedder.encode(needle, convert_to_tensor=True, normalize_embeddings=True)
    sim = float(util.cos_sim(emb_text, emb_needle))

    # Map cosine similarity → rubric score
    if sim < 0.2:
        return 1
    elif sim < 0.4:
        return 3
    elif sim < 0.6:
        return 5
    elif sim < 0.8:
        return 7
    else:
        return 10

