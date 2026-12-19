# Benchmark Artifacts

Frozen artifacts for reproducing the paper's F1 scores.

## Files

- `concept_similarity.npz`: read by `src/evaluate_predictions.py`. Contains two arrays: `labels` (length 3,793) and `similarity` (3,793 × 3,793, `float32`, values in `[0, 1]`, diagonal 1).
- `ground_truth.jsonl.gz`: 197,167 APS research articles from 2016 onward with APS-assigned PhySH labels. Each row contains `doi`, `title`, `disciplines`, and `concepts`.

## Usage

```bash
python src/evaluate_predictions.py \
  --gold benchmark/ground_truth.jsonl.gz \
  --predictions path/to/predictions.jsonl.gz \
  --output outputs/evaluation_metrics.json
```

`--concept-similarity` defaults to `benchmark/concept_similarity.npz`. When both files contain DOI fields, the evaluator aligns predictions to gold rows by DOI.

`concept_similarity.npz` is the matrix used for every score in the paper: cosines of Gemini `text-embedding-004` embeddings of the concept descriptions, affinely rescaled to [0, 1] from the least similar pair (off-diagonal mean 0.47). An earlier, thresholded variant of this file that was posted in this repository does not reproduce the published scores.

## Renamed concepts

Thirteen concepts were renamed in PhySH after the matrix was frozen. `ground_truth.jsonl.gz` and `../corpus/gold_canonical.jsonl.gz` carry the new names. The matrix and the label files in `../runs/` carry the names of the frozen vocabulary. The scores of the paper map the new names back with the `renames` table of `../corpus/concept_name_reconcile.json`, read from right to left, and leave out the nine concepts added after the freeze. With this step, `../runs/labels.jsonl.gz` scores concept exact F1 0.406 and concept semantic F1 0.839 on the 992 benchmark papers. Without it the two values are 0.405 and 0.837.

## Why the matrix is frozen

The taxonomy in `taxonomy/` is the current PhySH vocabulary and may include concepts added after the benchmark was constructed. Pinning to the released 3,793-concept artifact keeps benchmark scores comparable to the paper.
