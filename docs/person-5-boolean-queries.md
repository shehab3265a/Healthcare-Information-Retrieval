# Person 5 — Boolean Queries and Ranking

## Boolean logic

The phrase-match document sets from Person 4 are:
- `patient care`: `{d1, d5, d6}`
- `medical research`: `{d3, d5, d8}`

Therefore:
- `patient care AND medical research` uses intersection: `{d5}`
- `patient care AND NOT medical research` uses set difference: `{d1, d6}`

## Ranking method

Documents and query vectors use Task 2 TF-IDF:
- Weighted TF = `1 + log10(tf)` for positive TF.
- IDF = `log10(N / DF)`, kept at full precision during calculations.
- Similarity = cosine similarity between the query vector and each matching document vector.
- Ranking uses full-precision cosine scores; values are rounded to six decimal places only for output.

The earlier implementation used raw TF in document vectors, which produced an incorrect score for d5. Using the required weighted TF corrects the AND-query score to `0.829603` (four-decimal display: `0.8296`).

## Results

| Query | Document | Similarity |
| --- | --- | ---: |
| AND | d5 | 0.829603 |
| AND NOT | d1 | 1.000000 |
| AND NOT | d6 | 0.225318 |

## AND vs AND NOT

- **AND** returns documents that match both phrases.
- **AND NOT** returns documents matching the first phrase while excluding documents matching the second phrase.

## Run

From the repository root:

```bash
python src/boolean_queries.py
python src/boolean_queries.py --self-test
```

Results are written to `output/boolean_results.json`.
