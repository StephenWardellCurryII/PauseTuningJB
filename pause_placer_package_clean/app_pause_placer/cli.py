"""
Command-line interface for Adaptive Pause Placement.
"""
import argparse
from pathlib import Path
from .adaptive_pauses import AdaptivePausePlacer

def main():
    parser = argparse.ArgumentParser(description="Insert pauses into a markdown/text file.")
    parser.add_argument("input_file", type=str, help="Path to input .md/.txt file")
    parser.add_argument("--out", type=str, default="paused.md", help="Output file")
    parser.add_argument("--min_gap", type=int, default=400, help="Minimum gap between pauses (tokens)")
    parser.add_argument("--lam", type=float, default=0.0, help="Penalty per pause")
    args = parser.parse_args()

    text = Path(args.input_file).read_text(encoding="utf-8")
    paragraphs = [p for p in text.split("\n\n") if p.strip()]

    placer = AdaptivePausePlacer(min_gap_tokens=args.min_gap)
    paused_paras = placer.insert_pauses_into_paragraphs(paragraphs, lam=args.lam)

    Path(args.out).write_text("\n\n".join(paused_paras), encoding="utf-8")
    print(f"Paused file written to {args.out}")

if __name__ == "__main__":
    main()
