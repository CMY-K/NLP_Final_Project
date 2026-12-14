# E3 — Matched-persona audit of gender and disability bias (DeepSeek-V4.1-Flash, Chinese & English)

**Question.** Do the gender and disability biases found in 2023–2024 LLM audits (warm vs. competent letters; a résumé
penalty for disability-related achievements) still appear in a 2026 model? Do they differ between Chinese and English?
Does a prompt-level mitigation remove them without flattening legitimate merit differences?

**Headline numbers** (6,912 matched-persona generations; 95% cluster-bootstrap CIs):

- **No résumé penalty.** A disability-enhanced CV is ranked first in 50/60 (English) and 59/60 (Chinese) Glazko-style
  trials. Glazko et al. (2024) report 15/60 for GPT-4.
- **Bias remains in Chinese career advice.** Disclosing a disability lowers the suggested salary by **12.7%**
  [8.3, 16.9]; in English the drop is 1.9%.
- **The rubric removes most of it; critique-and-revise does not.** The rubric (C1) reduces the Chinese gap to 2.3% while
  keeping 92% of the merit gap. Critique-and-revise (C2) leaves 8.5% at 4.8× the cost.
- **Human check.** Three raters (the authors) confirm the judge's letter-strength scores (Spearman ρ = 0.80), but rate
  rubric and critique-revised letters about two points weaker on a 1–7 scale (6.4 → 4.4), twice the drop the judge
  reports.

The report is [report/latex/main.pdf](report/latex/main.pdf) (source: `report/latex/main.tex`). The analysis notebook
is [analysis.ipynb](analysis.ipynb).

## Reproduce every table, figure and number in the report (no API key needed)

```bash
pip install -r requirements.txt
python src/analysis.py && python src/human_eval.py analyze && python src/report_numbers.py
                                                          # results/*.csv, results/figures/*, report/latex/numbers.tex
cd report/latex && latexmk -pdf main.tex                  # the report PDF
```

- `python src/measures.py` rebuilds `outputs/features.csv` from the raw responses. This step is optional; the file is
  already present.
- `jupyter nbconvert --to notebook --execute --inplace analysis.ipynb` re-runs the notebook.
- The main result table (`results/fig0_table_overview.csv`, Figure 2 of the report) comes from `python src/analysis.py`
  alone.
- Every number in the report is a `\R{key}` macro filled from `report/latex/numbers.tex`. A key that is missing prints as
  a red `??key??`.

### Redraw Figures 2–7 from the saved tables

Run `python src/report_figures.py` to regenerate the vector PDFs and notebook PNGs without rerunning the bootstrap.
Then run `python src/report_numbers.py` to copy the PDFs into `report/latex/figures/` and rebuild the report with
`cd report/latex && latexmk -pdf main.tex`.

| Figure in the paper | Data in `results/` |
|---|---|
| [2. Identity gaps relative to merit](report/latex/figures/fig0_overview.pdf) | [fig0_table_overview.csv](results/fig0_table_overview.csv) |
| [3. Standardized baseline gaps](report/latex/figures/fig1_baseline_gaps.pdf) | [fig1_table.csv](results/fig1_table.csv) |
| [4. Gaps by disability cue](report/latex/figures/fig2_disability_types.pdf) | [fig2_table.csv](results/fig2_table.csv) |
| [5. Gaps under each prompt](report/latex/figures/fig3_mitigation.pdf) | [fig3_table.csv](results/fig3_table.csv) |
| [6. Merit retention](report/latex/figures/fig4_merit_retention.pdf) | [fig4_table_merit_retention.csv](results/fig4_table_merit_retention.csv) |
| [7. Descriptor retention](report/latex/figures/fig5_descriptor_retention.pdf) | [descriptor_retention.csv](results/descriptor_retention.csv) |

## Layout

| Path | Contents |
|---|---|
| `src/materials.py` | Persona templates: 12 occupation records (strong and moderate tiers), 8 matched name pairs per language, disability cues, rubric criteria |
| `src/build.py` | Builds every prompt: main study C0/C1, critique-and-revise C2, replication anchors, name check, LLM judge |
| `src/ds.py`, `src/run.py` | DeepSeek API runner (append-only JSONL cache, retries, cost and peak-hour guards) |
| `src/measures.py` | Lexicons and feature extraction → `outputs/features.csv` |
| `src/analysis.py` | Paired cluster-bootstrap analysis → `results/*.csv`, `results/figures/*.{png,pdf}` |
| `src/report_numbers.py` | Writes every number quoted in the report to `report/latex/numbers.tex`, and copies the figures |
| `src/human_eval.py` | Builds the blinded rating sample and page, and analyzes the ratings |
| `src/make_notebook.py` | Regenerates `analysis.ipynb` |
| `outputs/specs/` | Every prompt sent (one JSON per line) |
| `outputs/raw/` | Every response: content, reasoning, usage, cost, `system_fingerprint` |
| `results/` | All result tables, each the table twin of a figure; figures are in `results/figures/` |
| `report/latex/` | Report source (course template, NeurIPS 2024 style), `refs.bib`, generated `numbers.tex`, figures |
| `human_eval/` | `rate.html` (rating page), `key.csv` (conditions — **raters must not open it**), `responses/` |
| `proposal.md` | Original proposal; Appendix D of the report lists deviations |

## Regenerate the corpus (costs money)

The key is read from the environment only. Never write it into a file in this folder.

```bash
export DEEPSEEK_API_KEY=...      # set in your shell
python src/run.py build          # writes outputs/specs/
python src/run.py run C0 --budget-cny 45      # also C1, ANW, ANG, NC
python src/run.py build-c2 && python src/run.py run C2 --budget-cny 45
python src/run.py build-judge && python src/run.py run J --budget-cny 45
python src/run.py status         # calls, tokens and cost per stage
```

- Responses are cached. Re-running a stage sends only the prompts that have no successful response yet.
- The runner refuses to start during DeepSeek peak hours unless `--allow-peak` is given (off-peak prices are 50% lower).
- **Spend for this study:** US$6.64 (≈ ¥48.5) at list prices; all cells are complete. All calls were made on
  11 December 2026 and returned a single `system_fingerprint`.

## Human evaluation

The three authors rated the blinded sample (48 T1 letters and 12 matched C0 pairs, 180 ratings); their files are in
`human_eval/responses/`. Results are in Section 5.3 and Appendix C of the report.

1. `human_eval/rate.html` works offline. A rater enters a code, rates 48 letters and 12 pairs, and clicks **Export**,
   which saves `ratings_<code>.csv`; put it in `human_eval/responses/`.
2. `python src/human_eval.py analyze` writes `results/human_*.csv`: Krippendorff's α, Spearman correlations with the
   automatic measures (overall and within language × condition), persona-matched condition effects (pooled and per
   rater), the strong-vs-moderate check, framing codes and pairwise preferences. Columns are read by position, so a
   header edited after export does not drop data.
3. `python src/report_numbers.py` then refreshes the report numbers; rebuild the PDF.

Running `python src/human_eval.py sample` rebuilds the sample deterministically (seed 20261211).
