# Task sets

Both sets use only synthetic documents (generate them with `python data/synthetic/generate.py`, then `python -m app.seed`).
Pick the two sets so that they have the same sector mix, document types and total length. `analyze.py --assign` only assigns participants to conditions; the sets themselves are chosen by the facilitator.

## Set A: "Morning sector brief: Technology"
Documents: the latest earnings transcript, statement and two news items for each of the 4 Technology companies (the most recent quarter).
Deliverable (one page): (1) per-company revenue, EPS, gross margin and guidance; (2) 3 key risks across the sector; (3) overall sentiment per company with one line of justification; (4) one question for the next management meeting.

## Set B: "Morning sector brief: Healthcare"
Same structure, over the Healthcare companies.

## Checklist for blind scoring
For each company the scorer uses the manifest gold facts (`manifest.json`): revenue, EPS, gross margin, guided range, 2 qualitative facts, sentiment tone.
`quality_pct` = correct and present items / checklist items.
