import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from app_pause_placer.adaptive_pauses import AdaptivePausePlacer, simple_tokenize

# Config
target_tokens = 10000
min_gaps = [400, 800, 1200]
lam = 0.1
n_docs = 30
seed = 42
random.seed(seed)
np.random.seed(seed)

embedder = SentenceTransformer('all-MiniLM-L6-v2')

def generate_haystack_with_distractors(target_tokens):
    words = ["lorem", "ipsum", "dolor", "sit", "amet", "data", "model", "context", "pause", "token"]
    doc = []
    while len(doc) < target_tokens:
        sentence = " ".join(random.choices(words, k=random.randint(8, 15))) + "."
        doc.append(sentence)
    # Insert real needle
    needle = "SPECIAL_NEEDLE_SENTENCE_FOR_TESTING."
    insert_pos = random.randint(100, len(doc)-100)
    doc.insert(insert_pos, needle)
    # Add distractors
    for _ in range(5):
        distractor = "SPECIAL_NEEDLE_SENTENCE_DISTRACTOR."
        doc.insert(random.randint(50, len(doc)-50), distractor)
    return " ".join(doc), needle

def chunk_by_gap(text, gap):
    tokens = simple_tokenize(text)
    chunks = [" ".join(tokens[i:i+gap]) for i in range(0, len(tokens), gap)]
    return chunks

def chunk_by_pauses(text):
    chunks = text.split("<PAUSE>")
    return [chunk.strip() for chunk in chunks if chunk.strip()]

def retrieval_eval(docs_with_needles, chunking_fn):
    correct = 0
    for text, needle in docs_with_needles:
        chunks = chunking_fn(text)
        embeddings = embedder.encode(chunks)
        needle_vec = embedder.encode([needle])
        sims = cosine_similarity(needle_vec, embeddings)[0]
        best_chunk = chunks[np.argmax(sims)]
        if needle in best_chunk:
            correct += 1
    return correct / len(docs_with_needles)

results_em = {"No pauses": [], "Fixed": [], "APP": []}

# Generate dataset
docs_with_needles = [generate_haystack_with_distractors(target_tokens) for _ in range(n_docs)]

for gap in min_gaps:
    # No pauses
    no_pause_acc = retrieval_eval(docs_with_needles, lambda t: chunk_by_gap(t, gap))
    results_em["No pauses"].append(no_pause_acc)

    # Fixed pauses
    fixed_docs = []
    for text, needle in docs_with_needles:
        tokens = simple_tokenize(text)
        paused_tokens = []
        for i, tok in enumerate(tokens):
            paused_tokens.append(tok)
            if (i+1) % gap == 0:
                paused_tokens.append("<PAUSE>")
        fixed_docs.append((" ".join(paused_tokens), needle))
    fixed_acc = retrieval_eval(fixed_docs, chunk_by_pauses)
    results_em["Fixed"].append(fixed_acc)

    # APP pauses
    placer = AdaptivePausePlacer()
    app_docs = []
    for text, needle in docs_with_needles:
        paragraphs = text.split(". ")
        paused_paras = placer.insert_pauses_into_paragraphs(paragraphs, lam=lam, pause_token="<PAUSE>")
        paused_text = " ".join(paused_paras)
        app_docs.append((paused_text, needle))
        app_acc = retrieval_eval(app_docs, chunk_by_pauses)
        results_em["APP"].append(app_acc)

# Plot
for metric_name, values in results_em.items():
    plt.plot(min_gaps, values, marker='o', label=metric_name)
plt.xlabel("Min gap Δ (tokens)")
plt.ylabel("Recall@1 / EM rate")
plt.title("Semantic Retrieval EM vs Δ (Pause-based Chunking)")
plt.legend()
plt.savefig("semantic_em_vs_gap.png")
plt.show()
