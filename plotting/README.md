# Plotting Scripts

Scripts for reproducing the paper's plots from released labels and user-supplied metadata.

- `plot_label_coverage.py`: Fig. 1-style yearly coverage of no subject headings, PACS-era labels, and PhySH labels.
- `plot_discipline_trends.py`: discipline share and split-count stacked-bar plots in the style of Fig. 2.
- `plot_embedding.py`: discipline-colored UMAP scatter from coordinates and PhySH labels.
- `plot_concept_trends.py`: the concept-trajectory layout of Fig. 3 from the released labels and DOI/year metadata. With one label file, set `--min-run-count 1`.

The released label files carry DOI, title, and PhySH labels only, so the time-series plots require a separate metadata file with DOI and publication year.

For the paper-scale discipline-colored embedding, use `../embedding/umap_default_coordinates.csv.gz` — it covers the released run corpus and the coordinate-available ground-truth papers, generated from `gemini-embedding-2` title-plus-abstract embeddings after `StandardScaler` preprocessing.
