"""Build the vector index from data/documents/ and print the final counts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from concierge import config
from concierge.store import build_index

if __name__ == "__main__":
    s = build_index()
    print("Index built for Hotel Aurelia Grand (synthetic, fictional hotel)")
    print(f"  Documents : {s['documents']}")
    print(f"  Pages     : {s['pages']}")
    print(f"  Sections  : {s['sections']}")
    print(f"  Chunks    : {s['chunks']}  (mean {s['tokens_mean']} tokens, longest {s['tokens_max']}, model limit {config.MODEL_MAX_TOKENS})")
    print(f"  Vectors   : {s['vectors']} (one per chunk, table row and question heading), {s['dimensions']} dimensions")
    print(f"  Skipped as out of date: {', '.join(s['superseded']) or 'none'}")
