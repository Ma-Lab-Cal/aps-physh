# PhySH labels of the APS archive

All files are gzipped JSONL with one row per paper:

```json
{"doi": "10.1103/PhysRevSeriesI.1.1", "title": "A Study of the Transmission Spectra of Certain Substances in the Infra-Red",
 "predicted_disciplines": ["Atomic, Molecular & Optical"],
 "predicted_concepts": ["Infrared spectroscopy", "Light propagation, transmission & absorption", "Molecules"]}
```

| File | Papers | What it is |
| --- | --- | --- |
| `labels.jsonl.gz` | 559,913 | The labels of the paper. One labeling by Claude Sonnet 5.5 (`claude-sonnet-5-5`, reasoning effort low): the 540,660 corpus papers without author labels, the 17,777 papers of 2016 that also carry author labels, the 992 benchmark papers of 2017 and 2018, and 484 further papers with author labels. |
| `labels_2017_2018.jsonl.gz` | 37,514 | The same labeling for the other corpus papers of 2017 and 2018, which all carry author labels. Used to compare the labeling model with the authors on the same papers (Supplemental Material, Sec. S13). Six rows carry `"example_paper": true`: these papers are among the 30 examples shown to the model and are left out of every score. |
| `second_labeling_tenth.jsonl.gz` | 59,743 | A second, independent labeling of a random tenth of the papers in the two files above, with the same inputs. It gives the run-to-run spread (Sec. S13). |
| `independent_gemini/run_1.jsonl.gz` to `run_5.jsonl.gz` | 558,921 each | An independent labeling of the papers through 2016 by Gemini 2.5 Flash Lite Preview with a different prompt (1,000 in-context examples, batches of 50, five labelings with resampled examples). Used as a check by a model from a different vendor (Sec. S3). |

The map of the paper uses `labels.jsonl.gz` for papers through 2016 and the author labels in `../corpus/gold_canonical.jsonl.gz` from 2017 on.

How the labels were produced is described in `../labeling/README.md`. All labels are names of `../taxonomy/`.

## Notes on the independent labeling

- These five files were the released labels of the first version of this repository.
- In runs 2 to 5, 92,733 papers were labeled from the title alone although an abstract exists. Run 1 does not have this flaw and is the one used in the paper.
- In all five runs the number of concepts per paper changes abruptly at 2001.
- The files hold the research papers of the corpus through 2016 and 30 later papers (558,921 rows per run). 56 of these papers entered the corpus after the original labeling and carry labels made later with the same prompt by other models (`backfilled_labels` in `../corpus/canonical_corpus_rawverified.json`).

## Loading

```python
import pandas as pd
df = pd.read_json("runs/labels.jsonl.gz", lines=True, compression="gzip")
```

## Fields

- `doi`: APS DOI.
- `title`: article title from APS metadata, HTML stripped and Unicode normalized.
- `predicted_disciplines`: PhySH discipline labels in the order returned by the model.
- `predicted_concepts`: PhySH concept labels in the order returned by the model.

No other bibliographic, author, abstract, or full-text content is included. APS retains all rights to the underlying article text. See `../NOTICE`.

## License

Files in this directory are released under CC BY 4.0 (`../DATA_LICENSE`), subject to the attribution conditions in `../NOTICE`. The rest of the repository is under the MIT License (`../LICENSE`).
