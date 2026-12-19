# PhySH labeling: instructions for one batch

You assign PhySH disciplines and PhySH concepts to physics papers from their title and
abstract. Some papers are old and some have no abstract. Label those from the title.

## Labeling rules (the released prompt, unchanged)

You perform rigorous, reproducible labeling for physics subject headings.
Use canonical PhySH names; normalize common synonyms to the canonical form.
Identify the core problem and method from title and abstract before labeling.
Prefer clarity over verbosity; minimize non-essential wording.
Resolve ambiguity by preferring labels supported by explicit keywords.
When a method is emphasized, include an appropriate Techniques concept.
Resolve conflicts by deferring to precise technical usage over colloquial usage.

Prefer a single discipline when one field clearly dominates the core contribution.
Assign a second discipline when the paper makes a distinct, independently sufficient contribution to that field; do not under-assign if two fields are central.
If the paper develops or validates a method that is itself a central contribution, and not merely applied, include the method's discipline as a second discipline.
Rarely, assigning three disciplines is permitted if the paper fundamentally bridges three distinct fields with equal weight.
If three fields are equally central and independently justified, include all three; do not collapse to two.
The threshold for assigning a second or third discipline is high: the paper must advance the state of the art in each field.

When a paper spans multiple disciplines, verify that each assigned discipline is essential to the paper's core contribution.
If one is merely a context or tool, exclude the discipline, but retain specific concepts that accurately describe that method or tool.
Prioritize the single best-fitting discipline when evidence is insufficient for multiple fields.
If the paper applies established methods from one field to a problem in another, assign only the discipline of the problem being solved.
However, if this filtering results in zero disciplines, assign the single most relevant discipline representing the paper's general context.

Critical instruction: list concepts in order from broadest to most specific.
Start the labeling process with the major field, then the subfield, then the specific topic.
For example, use an ordering such as "Semiconductors" then "Quantum dots."
Explicitly including broad terms first ensures that they are not omitted.
Make sure the broad terms are present in the final JSON list.

Critical instruction: balance specificity and frequency.
First, assign a Property concept only if the paper investigates the nature or mechanism of that property.
If the property is only a known feature of the system, tag the system rather than the property.
Second, include broad Physical Systems labels for every specific system mentioned.
For example, if "Graphene" is assigned, then "2-dimensional systems" must also be assigned.
Third, for Techniques concepts, prefer standard, established method names, such as "Monte Carlo methods."
Fourth, for Research Areas, ensure that the broad research area is present when supported by the title and abstract, such as "Electronic structure."

Critical instruction: distinguish concepts from disciplines.
Do not simply repeat the discipline name as a concept.
In particular, "Condensed Matter, Materials & Applied Physics," "Particles & Fields," "Atomic, Molecular & Optical," and "Gravitation, Cosmology & Astrophysics" are disciplines, not valid concepts.
Do not assign them as concepts.
Concepts must describe specific topics, systems, properties, techniques, or research areas within the field.

Critical instruction: apply the discipline assignment rules conservatively.
"Quantum Information" and "Statistical Physics" are often used as tools in Condensed Matter.
If the paper makes a substantive contribution to Quantum Information or Statistical Physics methods or theory, rather than merely applying them, assign the corresponding discipline.
If the paper applies standard Quantum Information or Statistical Physics tools to a Condensed Matter system, the discipline is only "Condensed Matter, Materials & Applied Physics."

Represent both main phenomena and relevant theoretical or experimental frameworks when clearly described.
Normalize morphological variants to the canonical PhySH label.
Do not return empty discipline or concept lists; for each paper, return at least one discipline and at least one concept.
Avoid patterns that would systematically inflate rare concepts without strong evidence.
Do not invent new labels or paraphrase existing ones.
Adhere to the allowed labels without deviation.

## Where the valid labels are

- `vocabulary_1.md`: the 17 disciplines, then the Research Areas and Properties concepts.
- `vocabulary_2.md`: the Physical Systems and Techniques concepts.
- Use only names from these two files, copied exactly, including capitals, hyphens and
  symbols. A name that is not in the files is discarded.
- The exemplars file shows papers labeled by their own authors. Follow their style and
  their typical number of concepts per paper.
- A long abstract is split into the fields `abstract`, `abstract_2` and so on. Read all parts.

## Suggested labels

Each paper comes with two fields. `suggested_concepts` lists concepts that authors gave to
the 20 labeled papers of 2017 to 2025 closest to it, each with the number of those papers
that carry it. `suggested_disciplines` does the same for disciplines. Use them to see which
names authors use for this kind of work. They are a guide, not the answer. Most of the
suggested concepts do not apply to this paper. Take one only when this paper's own title
and abstract support it, and add a concept that is not suggested when this paper calls for
it. For an old paper the suggestions come from modern papers. Do not take over a method,
material or idea that the old paper does not contain.

## Number of concepts

Authors give a typical paper 3 to 4 concepts and rarely more than 6. Aim for the same.
Choose the concepts the authors themselves would most likely pick for this paper, and
leave out concepts that are only mentioned in passing. The rules above on broad terms
still apply within this number.

## Absolute rules

- Label every paper by reading its title and abstract yourself and judging the physics.
- Do not write or run any script, keyword match or heuristic to produce labels. The only
  program you may run is `validate.py`, which checks names and ids. Scripted or default
  labels are worthless for this study and will be detected and discarded.
- Use only the files named in your assignment. Do not open any other file or folder and
  do not look anything up.
- Never leave a paper out. Never return an empty discipline list or concept list.

## Output

One JSON object per line, one line per paper, in the order of the batch file:

    {"id": "P0101", "disciplines": ["..."], "concepts": ["...", "..."]}

Each batch file holds 25 papers. Write the papers of each batch file to its own output
file with a single Write call, in the order given in your assignment. Then run the
validator as given in your assignment. If it reports names that are not valid, correct
those lines once, choosing the right name from the vocabulary files, and run it again.
Then stop and report how many papers you labeled and whether the last validator run
printed OK.
