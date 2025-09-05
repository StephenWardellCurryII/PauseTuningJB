import random
import pandas as pd
import matplotlib.pyplot as plt

from app_pause_placer.adaptive_pauses import AdaptivePausePlacer, simple_tokenize
from app_pause_placer.eval_harness import build_haystack, insert_needle, fixed_paragraph_pauses, score_retrieval

# ---------- Controls ----------
gaps = [400, 800, 1200]
trials = 120
target_tokens = 8000
lookback_window = 200
random.seed(7)

seed = [
    "## Introduction",
    "Long contexts challenge attention over distance.",
    "## Background",
    "Prior work: sliding windows, retrieval, local-global attention.",
    "## Method",
    "We compute change + density + structure signals; insert <PAUSE>.",
    "## Experiments",
    "Measure retrieval under window constraints.",
    "## Results",
    "Adaptive placement improves recall at long lengths.",
    "## Conclusion",
    "APP is lightweight and effective."
]

def visible_suffix(text, window_tokens):
    toks = simple_tokenize(text)
    return " ".join(toks[-window_tokens:]) if len(toks) > window_tokens else " ".join(toks)

def last_segment_visible(text, window_tokens, pause_token="<PAUSE>"):
    suffix = text.split(pause_token)[-1]
    toks = simple_tokenize(suffix)
    return " ".join(toks[-window_tokens:]) if len(toks) > window_tokens else " ".join(toks)

rows = []
placer = AdaptivePausePlacer(min_gap_tokens=gaps[0])

for gap in gaps:
    for _ in range(trials):
        hay = build_haystack(seed, target_tokens)
        needle = f"UNIQUE_NEEDLE_{random.randrange(10**9)}"

        heads = [i for i, p in enumerate(hay) if p.strip().startswith("##")]
        pos = (heads[random.randrange(len(heads))] + 1) if heads else None
        hay2, _ = insert_needle(hay, needle, position=pos)

        # 1) No pauses
        ctx_no = "\n\n".join(hay2)
        score_no = score_retrieval(visible_suffix(ctx_no, lookback_window), needle)

        # 2) Fixed pauses
        ctx_fixed = "\n\n".join(fixed_paragraph_pauses(hay2))
        score_fixed = score_retrieval(last_segment_visible(ctx_fixed, lookback_window), needle)

        # 3) APP
        placer.min_gap = gap
        ctx_app = "\n\n".join(placer.insert_pauses_into_paragraphs(hay2, lam=0.0, pause_token="<PAUSE>"))
        score_app = score_retrieval(last_segment_visible(ctx_app, lookback_window), needle)

        rows.append({
            "gap": gap,
            "score_no": score_no,
            "score_fixed": score_fixed,
            "score_app": score_app,
            "pauses_fixed": len(hay2)-1,
            "pauses_app": ctx_app.count("<PAUSE>")
        })

# Save raw results
df = pd.DataFrame(rows)
df.to_csv("eval_results.csv", index=False)

# Aggregate
summary = df.groupby("gap").agg(
    score_no=("score_no","mean"),
    score_fixed=("score_fixed","mean"),
    score_app=("score_app","mean"),
    pauses_fixed=("pauses_fixed","mean"),
    pauses_app=("pauses_app","mean"),
).reset_index()
summary.to_csv("eval_summary.csv", index=False)
print(summary)

# Plots
plt.figure()
plt.plot(summary["gap"], summary["score_no"], marker="o", label="No pauses")
plt.plot(summary["gap"], summary["score_fixed"], marker="o", label="Fixed")
plt.plot(summary["gap"], summary["score_app"], marker="o", label="APP")
plt.xlabel("Min gap Δ (tokens)")
plt.ylabel("Average Relevance Score (1–10)")
plt.title(f"NIAH-style relevance vs Δ (window={lookback_window})")
plt.legend()
plt.savefig("score_vs_gap.png", dpi=160, bbox_inches="tight")

plt.figure()
plt.plot(summary["gap"], summary["pauses_fixed"], marker="o", label="Fixed")
plt.plot(summary["gap"], summary["pauses_app"], marker="o", label="APP")
plt.xlabel("Min gap Δ (tokens)")
plt.ylabel("Average pauses inserted")
plt.title("Token overhead vs Δ")
plt.legend()
plt.savefig("pauses_vs_gap.png", dpi=160, bbox_inches="tight")

print("Wrote: eval_results.csv, eval_summary.csv, score_vs_gap.png, pauses_vs_gap.png")
