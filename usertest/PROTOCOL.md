# User-testing protocol: report-preparation time and satisfaction

Goal: show with real analysts that FinAInsight cuts report-preparation time by **at least 40%** without losing quality,
and collect satisfaction (SUS) and in-product feedback.

**This kit only supplies the method and the analysis code. No participant data exists yet. The numbers can only come from a real study.**

## Design: within-subject, counterbalanced
- 8-12 analysts (the minimum for a usable confidence interval is ~8). Mix of seniority and sectors.
- Two **matched task sets**, A and B (see `tasks.md`). Each is a daily-report task of the same size and difficulty
  over a different set of synthetic documents.
- Each participant does one set **manually** (their normal tools: read documents, search, spreadsheet, note-taking) and the other with **FinAInsight**.
- Counterbalance: half do manual on A and tool on B, the other half the reverse; alternate which condition goes first. Assign with `analyze.py --assign N`.
- Use synthetic or anonymised documents only. Never use real proprietary material with an external AI provider.

## Session (about 90 minutes)
1. Consent and 10-minute orientation (tool demo only for the tool condition, using documents not in either task set).
2. Condition 1 (stopwatch; cap 40 min), then a 5-minute break.
3. Condition 2 (stopwatch; cap 40 min).
4. Quality scoring (blind, see below), then the SUS questionnaire and the open questions in `templates/survey.md`.

## Timing rules
- Start the clock when the participant opens the first document; stop when they submit the finished report.
- Record seconds in `results/timings.csv` (template: `templates/timings.csv`). Pauses for questions to the facilitator are subtracted.
- If the cap is reached, record the cap and set `completed=0`. These are analysed as right-censored (the reduction is then conservative).

## Quality control (so speed is not bought with sloppiness)
- Each report is scored blind (condition hidden) by a second senior analyst against the checklist of key facts for that task set
  (`tasks.md` lists them; the generator's gold facts in `data/synthetic/output/manifest.json` are the source).
- Record `quality_pct` (share of checklist facts correct and present) in `timings.csv`. The analysis reports the quality difference and fails
  the 40% claim if the tool condition scores more than 5 points lower (`--max-quality-drop`).

## Metrics
| Metric | Source | Target |
|---|---|---|
| Time reduction (paired, % of manual time) | `timings.csv` | >= 40%, with the **lower bound of the 95% CI** also reported |
| Report quality (tool vs manual) | `timings.csv` | no more than 5 points lower |
| SUS score | `sus.csv` | >= 68 (industry average) |
| Perceived accuracy of summaries | in-product feedback (thumbs / rating / corrections) | positive rate >= 85% |
| Summary accuracy (automated) | `eval/run_eval.py` | >= 85% |

## Running the analysis
```
python usertest/analyze.py --timings usertest/results/timings.csv --sus usertest/results/sus.csv --db backend/finainsight.db
python usertest/analyze.py --demo      # runs on built-in FAKE data to show the output format. Not a result.
```
The report is written to `usertest/results/report.md`.

## Threats to validity (state them in any write-up)
- Small sample; learning effects (mitigated by counterbalancing and matched sets).
- Synthetic documents are cleaner than real filings; real-world time savings may differ.
- Facilitator and participant know which condition is the product under test (demand effects). Blind quality scoring reduces, but does not remove, this.
- The offline extractive engine is not the production engine; repeat the study with the Claude engine enabled on approved documents.
