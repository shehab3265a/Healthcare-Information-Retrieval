import json
import math
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent
output_folder = project_dir / "output"

files = [p for p in output_folder.iterdir() if p.is_file() and "tf_df_idf" in p.name]

input_path = files[0]
output_path = output_folder / "tfidf_normalized.json"

with open(input_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Read weighted_tf 
weighted_tf = data["weighted_tf"]
idf = data["idf"]

terms = sorted(weighted_tf.keys())
docs = list(weighted_tf[terms[0]].keys()) if terms else []

# 1) Calculate TF-IDF by Weighted TF
tfidf = {}
for term in terms:
    tfidf[term] = {}
    term_idf = idf.get(term, 0.0)
    for doc in docs:
        w_tf = weighted_tf[term].get(doc, 0.0)
        tfidf[term][doc] = round(w_tf * term_idf, 4)

# 2) Calculate Euclidean length for each document
doc_lengths = {}
for doc in docs:
    s = sum(tfidf[term][doc] ** 2 for term in terms)
    doc_lengths[doc] = round(math.sqrt(s), 4) if s > 0 else 0.0

# 3) Calculate Normalized TF-IDF Matrix
norm_tfidf = {}
for term in terms:
    norm_tfidf[term] = {}
    for doc in docs:
        length = doc_lengths[doc]
        norm_tfidf[term][doc] = round(tfidf[term][doc] / length, 4) if length > 0 else 0.0

print("Document Vector Lengths:")
for doc in docs:
    print(f"  {doc}: {doc_lengths[doc]}")

print("\nTF-IDF Matrix:")
for term in terms:
    print(f"  {term}: {tfidf[term]}")

print("\nNormalized TF-IDF Matrix:")
for term in terms:
    print(f"  {term}: {norm_tfidf[term]}")

final_data = {
    "tfidf": tfidf,
    "doc_lengths": doc_lengths,
    "normalized_tfidf": norm_tfidf,
}

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(final_data, f, indent=2)

print("\nDone! Saved to", output_path)
