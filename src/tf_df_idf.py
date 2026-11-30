import json
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
POS_INDEX_FILE = BASE_DIR / "output" / "positional_index.json"
OUTPUT_FILE = BASE_DIR / "output" / "tf_df_idf.json"

NUM_DOCS = 10
DOCS = [f"d{i}" for i in range(1, NUM_DOCS + 1)]


def main():
    with open(POS_INDEX_FILE, "r", encoding="utf-8") as f:
        pos_index = json.load(f)

    tf_result = {}
    weighted_tf_result = {}
    df_result = {}
    idf_result = {}

    for term in sorted(pos_index.keys()):
        postings = pos_index[term]

        # Raw TF
        tf_result[term] = {
            doc: len(postings.get(doc, []))
            for doc in DOCS
        }

        # Weighted TF
        weighted_tf_result[term] = {
            doc: 1 + math.log10(tf) if tf > 0 else 0
            for doc, tf in tf_result[term].items()
        }

        # DF
        df = len(postings)
        df_result[term] = df

        # IDF
        idf = math.log10(NUM_DOCS / df) if df > 0 else 0
        idf_result[term] = idf

    print("Term | DF | IDF")
    print("-" * 35)

    for term in sorted(pos_index.keys()):
        print(f"{term} | {df_result[term]} | {idf_result[term]:.4f}")

    print("\nRaw TF (non-zero):")

    for term in sorted(pos_index.keys()):
        counts = {
            doc: val
            for doc, val in tf_result[term].items()
            if val > 0
        }
        print(f"{term}: { {doc: round(value, 4) for doc, value in counts.items()} }")

    print("\nWeighted TF (non-zero):")

    for term in sorted(pos_index.keys()):
        counts = {
            doc: val
            for doc, val in weighted_tf_result[term].items()
            if val > 0
        }
        display_counts = {doc: round(value, 4) for doc, value in counts.items()}
        print(f"{term}: {display_counts}")

    final_output = {
        "tf": tf_result,
        "weighted_tf": weighted_tf_result,
        "df": df_result,
        "idf": idf_result
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print(f"\nDone! Saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
