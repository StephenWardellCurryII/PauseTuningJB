"""
Adaptive Pause Placement (APP) module.
"""
import re
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    DEFAULT_ENCODER = SentenceTransformer("all-MiniLM-L6-v2")
except ImportError:
    DEFAULT_ENCODER = None

def simple_tokenize(text):
    """Simple whitespace tokenizer."""
    return text.split()

def content_ratio(text):
    """Compute ratio of non-stopword tokens to total tokens."""
    tokens = simple_tokenize(text)
    if not tokens:
        return 0
    stops = set(["the", "a", "an", "and", "or", "in", "of", "to"])
    nonstops = [t for t in tokens if t.lower() not in stops]
    return len(nonstops) / len(tokens)

def struct_flag(text):
    """Detect structural cues (headings, lists)."""
    return bool(re.match(r"^(#+\s|\d+\.|[-*]\s)", text.strip()))

class AdaptivePausePlacer:
    """
    Places pauses in a document based on semantic shifts, content density, and structure.
    """
    def __init__(self, min_gap_tokens=400, encoder=None):
        self.min_gap = min_gap_tokens
        self.encoder = encoder if encoder is not None else DEFAULT_ENCODER

    def _encode_paragraphs(self, paragraphs):
        if self.encoder is None:
            return np.array([np.array([len(p)]) for p in paragraphs], dtype=float)
        embs = self.encoder.encode(paragraphs, convert_to_numpy=True, normalize_embeddings=True)
        return np.array(embs)

    def insert_pauses_into_paragraphs(self, paragraphs, embeddings=None, lam=0.0, pause_token="<PAUSE>"):
        if embeddings is None:
            embeddings = self._encode_paragraphs(paragraphs)
        pauses = []
        last_pause_idx = 0
        out_paras = []
        for i, para in enumerate(paragraphs):
            out_paras.append(para)
            if i == len(paragraphs) - 1:
                break
            token_count_since_pause = sum(len(simple_tokenize(p)) for p in paragraphs[last_pause_idx:i+1])
            if token_count_since_pause < self.min_gap:
                continue
            sim = np.dot(embeddings[i], embeddings[i+1])
            density_next = content_ratio(paragraphs[i+1])
            struct_next = struct_flag(paragraphs[i+1])
            score = (1 - sim) + 0.5 * density_next + (0.5 if struct_next else 0) - lam
            if score > 0.5:
                out_paras.append(pause_token)
                last_pause_idx = i+1
        return out_paras
