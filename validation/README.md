# Validation data

Data behind the validation analyses of the paper (End Matter, Appendix C, and the Supplemental Material). Section numbers refer to the Supplemental Material.

| File | What it is | Rows |
| --- | --- | --- |
| `reference_annotations_440.jsonl` | Blind reference annotations of the era-stratified sample: 400 papers in eight eras and 40 hidden controls of 2016 (Sec. S1) | 440 |
| `reference_annotations_1000.jsonl` | Reference annotations of the 1,000-paper evaluation subset of 2016 (Sec. S1) | 1,000 |
| `anchor100_annotations.jsonl` | The 100 papers from before 1946 whose reference labels the authors reviewed, with written rationales (Sec. S1) | 100 |
| `discipline_panel/` | The from-scratch panel of five annotators on 30 papers: the instruction sheet, the key, and one file per annotator (Sec. S1) | 30 papers |
| `audit_qist/audit_130.csv` | Audit of the 130 papers in the journals that ended before 1970 that carry the Quantum Information discipline: category A to D and a note per paper (Sec. S5) | 130 |
| `perconcept_all.csv` | Exact precision and recall per concept on the papers of 2016 with author labels, all concepts with at least 20 occurrences (Sec. S4) | 1,178 |
| `benchmark_heldout_dois.txt` | Identifiers of the held-out benchmark of 2017 and 2018. Seven identifiers occur twice in the original list and one paper is not a corpus paper, which leaves the 992 benchmark papers of the paper | 993 |
| `propagation/w4_propagation_assignments.jsonl.gz` | Disciplines assigned by label propagation over the APS citation graph (Sec. S6) | 554k |
| `robustness/` | Labels by two further Claude models and under two prompt variants, with keys, and the discipline labels of the same two models for 50,817 and 32,124 papers of the archive (`archive_relay_sonnet.jsonl.gz`, `archive_relay_haiku.jsonl.gz`) (Sec. S3) | see names |
| `classifiers/scibert_finetuned.jsonl.gz`, `scibert_finetuned_citations.jsonl.gz`, `tfidf.jsonl.gz`, `tfidf_citations.jsonl.gz` | Predictions of the supervised classifiers on the 558,921 papers they were applied to and on the 992 benchmark papers (Sec. S11) | 559,913 each |
| `keyword_check/` | Yearly keyword counts and the comparison with the labels for the 19 concepts of Fig. 3 (Sec. S14) | |

The files carry DOIs, years and labels. No abstracts or full text are included.
