# How the labels of the paper were produced

The labels in `../runs/labels.jsonl.gz` come from one labeling by Claude Sonnet 5.5 (Anthropic, model identifier `claude-sonnet-5-5`), with the reasoning effort set to low. The full description is in the Supplemental Material of the paper, Secs. S8 and S10.

## Files

| File | What it is |
| --- | --- |
| `instructions.md` | The instruction file every session read, word for word. |
| `vocabulary_1.md`, `vocabulary_2.md` | The valid PhySH names given to the model: 17 disciplines and 3,793 concepts. |
| `validate.py` | The validator every session ran on its output: paper identifiers complete, every name in the vocabulary, no empty list. |
| `example_papers.txt` | The DOIs of the 30 author-labeled example papers shown to every session. Their labels are in `../benchmark/ground_truth.jsonl.gz`. |

## Protocol

- The labeling ran as independent sessions of the model. Each session read the instruction file, the two vocabulary files, the 30 example papers with their author labels, and 100 papers to label, in four files of 25.
- The papers were assigned to sessions in one fixed random order over all years.
- For each paper the model saw the title, the abstract and the suggested labels. It did not see the year or the journal.
- Suggested labels: the disciplines and concepts that authors assigned to the 20 papers closest to the paper among 176,706 author-labeled papers of 2017 to 2025, each with the number of the 20 papers that carry it. Closeness is the cosine similarity of SPECTER2 embeddings of title and abstract. Concepts carried by at least two of the 20 papers are listed, the list is filled up to 12 concepts when fewer qualify, and it is cut at 30. The papers of 2016 with author labels and the benchmark papers are not in this pool. A paper that is in the pool leaves itself out.
- Each session ran `validate.py`, corrected the reported lines once, and ran it again.

Titles and abstracts are not redistributed here. They are available from APS (see the main `README.md`).
