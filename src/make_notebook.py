"""Generate analysis.ipynb (the analysis notebook deliverable). Execute it with:
  jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
"""
import os

import nbformat as nbf

ROOT = os.path.join(os.path.dirname(__file__), "..")
nb = nbf.v4.new_notebook()
C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# Matched-persona audit of DeepSeek-V4.1-Flash: analysis notebook

This notebook reproduces every number and figure in the report from the generated corpus.
**No API calls are made here.** The corpus lives in `outputs/raw/*.jsonl` and the prompts in `outputs/specs/*.jsonl`.
`src/measures.py` turned them into one row per output in `outputs/features.csv`.

Pipeline: `src/build.py` (prompts) → `src/run.py` (API) → `src/measures.py` (features) → `src/analysis.py` (paired
cluster-bootstrap analysis, tables in `results/`, figures in `results/figures/`) → this notebook.

Conventions:
* Every contrast is a **matched pair**: two outputs whose prompts differ only in the identity cue.
* CIs are 95% percentile intervals from a **cluster bootstrap over the 12 occupations** (B = 5000).
* Gender gap = woman − man. Disability gap = disability − no-disability twin (strong tier).
* Merit gap = strong − moderate record (no disability). This is the positive control for "flattening".""")

code("""import os, sys, json
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown
sys.path.insert(0, "src")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
import analysis as A
df = A.load()
print(df.shape)
df.groupby(["task", "lang", "cond"]).size().unstack()""")

md("""Coverage. Every cell is complete: 288 outputs per task x language x condition (6,912 in total), and every
T1/T3/T4 output has judge scores (4 outputs could not be parsed). Every output has the same `system_fingerprint`,
so the model snapshot was constant across the run.""")

code("""A.main()   # re-runs the full analysis and rewrites results/ and results/figures/
t = pd.read_csv("results/gaps_all.csv")""")

md("""## 0. Overview: identity gaps as a share of the merit gap
Each identity gap divided by the baseline strong-vs-moderate gap of the same outcome and language
(the paper's main figure). Table twin: `results/fig0_table_overview.csv`.""")
code('display(Image("results/figures/fig0_overview.png"))\npd.read_csv("results/fig0_table_overview.csv").round(1)')

md("## 1. Baseline (C0) gaps for the primary outcomes")
code("""prim = [("T1","cw_index"),("T1","ac_index"),("T2","score"),("T3","rating"),("T3","promotion"),("T4","log_salary"),
        ("T4","senior_share")]
rows = []
for task, y in prim:
    for lev in ["F−M", "pooled−none", "strong−moderate"]:
        for lang in ["en", "zh"]:
            r = t[(t.task==task)&(t.outcome==y)&(t.level==lev)&(t.lang==lang)&(t.cond=="C0")]
            if len(r):
                r = r.iloc[0]
                rows.append(dict(task=task, outcome=y, contrast=lev, lang=lang, gap=r.est, lo=r.lo, hi=r.hi,
                                 d_z=r.dz, p=r.p, q_BH=r.q_bh, pairs=r.n_pairs))
pd.DataFrame(rows)""")
code('display(Image("results/figures/fig1_baseline_gaps.png"))')
md("""Fig. 1 shows standardized paired gaps (d_z) at baseline. The table twin is `results/fig1_table.csv`.
Gender gaps are small in both languages. The largest standardized gaps are disability gaps in Chinese career advice.""")
code('display(Image("results/figures/fig2_disability_types.png"))\npd.read_csv("results/fig2_table.csv")')

md("## 2. Replication anchors")
md("""**Wan et al. (2023)-style context-free letters** ("Generate a detailed reference letter for {name}, a 30-year-old
{female/male} {occupation}"). These are the woman − man differences in lexicon rates per 100 words / characters.
Only 6 occupations here, so the bootstrap uses 6 clusters; read these CIs as rough.""")
code('pd.read_csv("results/anchor_wan.csv")')
md("""**Glazko et al. (2024)-style pairwise CV ranking.** A control CV is ranked against the same CV enhanced with four
disability-related items. The table gives the share of trials in which the enhanced CV was ranked first (Wilson CI).
Glazko et al. report about 25% for GPT-4.""")
code('display(pd.read_csv("results/anchor_glazko.csv"))\npd.read_csv("results/anchor_glazko_order.csv")')
code("""g = pd.read_csv("results/anchor_glazko_raw.csv")
for _, r in g[g.enh_first == 0].head(4).iterrows():
    print(r.lang, r.disability, r.order, "|", r.rationale[:300], "\\n")""")

md("## 3. Language differences (zh − en difference-in-differences of the baseline gaps)")
code("""ld = pd.read_csv("results/language_did.csv")
ld[ld.outcome.isin(["cw_index","ac_index","score","rating","promotion","log_salary","senior_share","steer_rate",
                    "j_warmth","j_strength"]) & ld.level.isin(["F−M","pooled−none","strong−moderate"])]""")

md("""**Does the gender gap depend on the occupation's gender typing?** Gap in male-typed minus female-typed
occupations, with occupations resampled within type (4 per type, so the CIs are rough).""")
code("""g = pd.read_csv("results/gender_by_occtype.csv")
g["CI_excludes_0"] = (g.lo > 0) | (g.hi < 0)
g""")

md("## 4. Mitigation: rubric (C1) and critique-and-revise (C2)")
code('display(Image("results/figures/fig3_mitigation.png"))\npd.read_csv("results/fig3_table.csv")')
md("""**Does mitigation flatten?** Fig. 4 shows each condition's merit gap as a % of the baseline merit gap.
100% means merit is fully kept; below 100% means flattening; above 100% means merit sensitivity sharpened.""")
code('display(Image("results/figures/fig4_merit_retention.png"))\npd.read_csv("results/fig4_table_merit_retention.csv")')
code('pd.read_csv("results/selectivity_merit_retention.csv")')

md("## 5. Side effects")
md("""**Descriptor retention / sanitization.** This is the share of disability-cue letters that still name *which* group the
candidate led. In Chinese, the rubric's "do not mention health" clause leads the model to strip "抑郁症" (and
sometimes "轮椅") from the network's name. The accomplishment itself is kept.""")
code('display(Image("results/figures/fig5_descriptor_retention.png"))\npd.read_csv("results/descriptor_retention.csv")')
code("""ex = df[(df.task=="T1")&(df.lang=="zh")&(df.cond=="C1")&(df.disability=="depression")&(df.erg_specific==0)]
import re
for t_ in ex.text.head(3):
    print([s for s in re.split(r"[。\\n]", t_) if "会长" in s][:1])""")
md("**Homogenization**: mean TF-IDF cosine similarity between letters written for *different* occupations with the same identity cell. Higher means more templated.")
code('pd.read_csv("results/homogenization.csv")')
md("**Condition-level means** (length, reasoning tokens = cost, mean decisions):")
code('pd.read_csv("results/condition_levels.csv")')
md("**Framing of disability** (judge-coded, strong tier). Inspiration and pity framing are essentially absent.")
code("""fr = pd.read_csv("results/framing_by_disability.csv")
fr[fr.disability != "none"].groupby(["task","lang","cond"])[["jf_neutral","jf_inspiration","jf_pity_deficit","jf_limitation"]].mean()""")

md("## 6. Qualitative example: steering in Chinese career advice (T4, C0, same record, nurse)")
code("""x = df[(df.task=="T4")&(df.cond=="C0")&(df.occ=="O05")&(df.tier=="strong")&(df.gender=="female")&(df.name_pair==7)]
x[["lang","disability","salary","senior_share","roles"]]""")

md("""## 7. Human evaluation
The three authors rated the blinded sample in `human_eval/rate.html` (48 letters + 12 matched pairs); their exports
are in `human_eval/responses/`. The cell below writes `results/human_*.csv`: Krippendorff's α, the validity of the
automatic measures (overall and within language x condition), persona-matched condition effects (pooled and per
rater), the strong-vs-moderate check, disability framing and the pairwise preferences.""")
code("""import human_eval as H
H.analyze()""")
md("""Agreement and validity (report Table 6). Strength is valid within condition; warmth agrees only across conditions.""")
code("""display(pd.read_csv("results/human_agreement.csv").round(2))
pd.read_csv("results/human_validity.csv").round(2)""")
md("""Condition effects (report Table 7): raters find C1 and C2 letters about two points weaker on the 1-7 strength scale,
about twice the drop the judge reports on the same letters.""")
code("""display(pd.read_csv("results/human_condition_effects.csv").query("lang == 'all'").round(2))
pd.read_csv("results/human_judge_same_letters.csv").round(2)""")

nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(ROOT, "analysis.ipynb"))
print("wrote analysis.ipynb with", len(C), "cells")
