# Person 4 — Phrase Queries and Ranking

## Phrase matching

The phrase search uses the positional index and requires every term to occur in the correct order at consecutive positions. It returns matching document IDs and the occurrence offsets for each document.

Each occurrence includes:
- `phrase_token_ranges`: inclusive start/end token positions using the positional index's 1-based convention.
- `python_starting_positions`: 0-based start offsets suitable for Python slicing.

For example, the phrase `patient care` occurs in document `d5` at token ranges `[1, 2]` and `[7, 8]`, corresponding to Python starting offsets `0` and `6`.

## Ranking

Document and query vectors use the Task 2 TF-IDF weighting:
- Weighted TF = `1 + log10(tf)` for positive term frequency.
- IDF = `log10(N / DF)`, kept at full precision during vector and similarity calculations.
- Similarity = cosine similarity between the query vector and each phrase-matching document vector.

The ranking values in `output/phrase_results.json` are rounded to four decimal places. The ranking is ordered using the unrounded cosine scores.

## Expected results

| Phrase | Matching documents | Top-ranked document | Similarity |
| --- | --- | --- | ---: |
| `patient care` | d1, d5, d6 | d1 | 1.0000 |
| `medical research` | d3, d5, d8 | d5 | 0.6325 |

## Run

From the repository root:

```bash
python src/phrase_queries.py
python src/phrase_queries.py --self-test
```

The generated results are saved to `output/phrase_results.json`.
