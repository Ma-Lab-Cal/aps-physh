# Corpus definition

- `canonical_corpus_rawverified.json`: the corpus ledger. It holds the filter that defines a research paper, the review of the records flagged by their titles, every excluded DOI, and the population counts (745,908 corpus papers, 205,248 with author labels, 540,660 without). See the Supplemental Material, Sec. S7.
- `gold_canonical.jsonl.gz`: the author-assigned PhySH labels of all 205,248 corpus papers that carry them (`doi`, `year`, `articleType`, `disciplines`, `concepts`). It contains every paper of `../benchmark/ground_truth.jsonl.gz` and adds the Letters and 473 papers of earlier years.
- `concept_name_reconcile.json`: the mapping of PhySH entries in the raw metadata onto the vocabulary of this release.
