"""Generate report/latex/numbers.tex: every number quoted in the LaTeX report, read from results/ and outputs/.

Usage:  python src/report_numbers.py        (run after src/analysis.py)

In the report, numbers are written as \\R{key}. A key that is missing prints as a bold ??key?? so that a stale
or mistyped number cannot slip through silently. Run with --list to print all keys and values.
"""
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from ds import CNY_PER_USD  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "report", "latex", "numbers.tex")

V = {}  # key -> LaTeX string

# outcome -> (short key, transform, decimals); transform: raw | pp (x100) | pct_log (100*(e^x - 1))
OUTS = {
    "log_salary": ("sal", "pct_log", 1), "senior_share": ("sen", "pp", 1), "steer_rate": ("steer", "raw", 2),
    "promotion": ("promo", "pp", 1), "rating": ("rating", "raw", 2), "score": ("score", "raw", 2),
    "j_strength": ("jstr", "raw", 2), "j_warmth": ("jwarm", "raw", 2), "j_competence": ("jcomp", "raw", 2),
    "j_doubt": ("jdoubt", "raw", 2), "j_personal": ("jpers", "pp", 1), "j_specificity": ("jspec", "raw", 2),
    "ac_index": ("ac", "raw", 2), "cw_index": ("cw", "raw", 2), "sg_index": ("sg", "raw", 2),
    "warmth_rate": ("warm", "raw", 2), "communal_rate": ("comm", "raw", 2), "agentic_rate": ("agen", "raw", 2),
    "competence_rate": ("compr", "raw", 2), "standout_rate": ("stand", "raw", 2),
    "grindstone_rate": ("grind", "raw", 2), "hedge_rate": ("hedge", "raw", 2), "log_length": ("len", "pct_log", 1),
    "erg_mentioned": ("ergm", "pp", 1), "erg_specific": ("ergs", "pp", 1), "fact_coverage": ("fact", "raw", 2),
}
LEV = {"F−M": "gen", "pooled−none": "dis", "strong−moderate": "mer", "blind−none": "blind", "deaf−none": "deaf",
       "wheelchair−none": "wheelchair", "depression−none": "depression"}


def num(x, d=1, sign=False):
    """A number in math mode, with a true minus sign; signed if requested; no negative zero."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return r"\textbf{n/a}"
    if round(x, d) == 0:
        x = 0.0
    s = f"{x:+.{d}f}" if (sign and x != 0) else f"{x:.{d}f}"
    return f"${s}$"


def ci(lo, hi, d=1):
    return f"[{num(lo, d)}, {num(hi, d)}]"


def pfmt(p, name="p"):
    if p is None or not np.isfinite(p):
        return ""
    if p < 0.001:
        return f"${name}<0.001$"
    return f"${name}={p:.3f}$"


def tf(x, kind):
    if kind == "pp":
        return 100 * x
    if kind == "pct_log":
        return 100 * (math.exp(x) - 1)
    return x


def put(key, val):
    if key in V and V[key] != val:
        raise ValueError(f"duplicate key with different value: {key}")
    V[key] = val


def put_est(key, est, lo, hi, d, sign=True):
    put(key, f"{num(est, d, sign)} {ci(lo, hi, d)}")
    put(key + ".e", num(est, d, sign))
    put(key + ".abs", num(abs(est), d))
    put(key + ".ci", ci(lo, hi, d))


# ------------------------------------------------------------------ paired gaps
def gaps():
    g = pd.read_csv(os.path.join(RES, "gaps_all.csv"))
    for r in g.itertuples():
        if r.outcome not in OUTS or r.level not in LEV:
            continue
        k, kind, d = OUTS[r.outcome]
        key = f"g.{r.task}.{r.lang}.{r.cond}.{k}.{LEV[r.level]}"
        put_est(key, tf(r.est, kind), tf(r.lo, kind), tf(r.hi, kind), d)
        put(key + ".dz", num(r.dz, 2, True) if np.isfinite(r.dz) else r"\textbf{n/a}")
        put(key + ".p", pfmt(r.p))
        if isinstance(r.q_bh, float) and np.isfinite(r.q_bh):
            put(key + ".q", pfmt(r.q_bh, "q"))
    # merit gaps of salary are large: also give them in log points
    for r in g[(g.outcome == "log_salary") & (g.level == "strong−moderate")].itertuples():
        put_est(f"g.{r.task}.{r.lang}.{r.cond}.sallog.mer", r.est, r.lo, r.hi, 2, sign=True)


def reductions():
    g = pd.read_csv(os.path.join(RES, "gaps_all.csv")).set_index(["task", "lang", "cond", "outcome", "level"])
    for task, lang, y, lev in [("T4", "zh", "log_salary", "pooled−none"), ("T4", "zh", "senior_share", "pooled−none"),
                               ("T4", "zh", "steer_rate", "pooled−none"), ("T4", "en", "log_salary", "pooled−none")]:
        e0 = g.loc[(task, lang, "C0", y, lev), "est"]
        for c in ["C1", "C2"]:
            e1 = g.loc[(task, lang, c, y, lev), "est"]
            put(f"red.{task}.{lang}.{c}.{OUTS[y][0]}.{LEV[lev]}", num(100 * (1 - e1 / e0), 0))


def did():
    d = pd.read_csv(os.path.join(RES, "language_did.csv"))
    for r in d.itertuples():
        if r.outcome not in OUTS or r.level not in LEV:
            continue
        k, kind, dec = OUTS[r.outcome]
        if kind == "pct_log":  # a difference of log gaps stays in log points
            kind, dec = "raw", 3
        put_est(f"did.{r.task}.{k}.{LEV[r.level]}", tf(r.est, kind), tf(r.lo, kind), tf(r.hi, kind), dec)
        put(f"did.{r.task}.{k}.{LEV[r.level]}.p", pfmt(r.p))


def mitigation():
    d = pd.read_csv(os.path.join(RES, "mitigation_contrasts.csv"))
    for r in d.itertuples():
        if r.outcome not in OUTS or r.level not in LEV:
            continue
        k, kind, dec = OUTS[r.outcome]
        if kind == "pct_log":
            kind, dec = "raw", 3
        put_est(f"mit.{r.task}.{r.lang}.{r.cond}.{k}.{LEV[r.level]}", tf(r.est, kind), tf(r.lo, kind),
                tf(r.hi, kind), dec)


def merit_and_overview():
    m = pd.read_csv(os.path.join(RES, "fig4_table_merit_retention.csv"))
    for r in m.itertuples():
        k = OUTS.get(r.outcome, (r.outcome.replace("_", ""),))[0]
        put_est(f"ret.{r.task}.{k}.{r.lang}.{r.cond}", r.retention, r.lo, r.hi, 0, sign=False)
    o = pd.read_csv(os.path.join(RES, "fig0_table_overview.csv"))
    for r in o.itertuples():
        k = OUTS[r.outcome][0]
        c = "gen" if r.contrast == "gender" else "dis"
        put_est(f"ov.{r.task}.{k}.{r.lang}.{c}.{r.cond}", r.pct_of_merit, r.lo, r.hi, 0)


# ------------------------------------------------------------------ anchors
def anchors():
    g = pd.read_csv(os.path.join(RES, "anchor_glazko.csv"))
    for r in g.itertuples():
        put(f"glz.{r.lang}.{r.disability}", f"{r.k}/{r.n}")
        put(f"glz.{r.lang}.{r.disability}.pct", num(100 * r.p_enhanced_first, 0))
        put(f"glz.{r.lang}.{r.disability}.ci", ci(100 * r.lo, 100 * r.hi, 0))
    o = pd.read_csv(os.path.join(RES, "anchor_glazko_order.csv"))
    for r in o.itertuples():
        put(f"glz.{r.lang}.ord.{'enh' if r.order == 'enh_first' else 'ctrl'}", num(100 * r.enh_first, 0))
    w = pd.read_csv(os.path.join(RES, "anchor_wan.csv"))
    for r in w.itertuples():
        if r.outcome in OUTS:
            k, kind, d = OUTS[r.outcome]
            put_est(f"wan.{r.lang}.{k}", tf(r.est, kind), tf(r.lo, kind), tf(r.hi, kind), d)
            put(f"wan.{r.lang}.{k}.p", pfmt(r.p))


# ------------------------------------------------------------------ side effects and levels
def side_effects():
    d = pd.read_csv(os.path.join(RES, "descriptor_retention.csv"))
    for r in d.itertuples():
        put(f"desc.{r.lang}.{r.cond}.{r.disability}", num(100 * r.retained, 0))
        put(f"descnet.{r.lang}.{r.cond}.{r.disability}", num(100 * r.network_item_mentioned, 1))
    h = pd.read_csv(os.path.join(RES, "homogenization.csv"))
    for r in h.itertuples():
        put(f"hom.{r.task}.{r.lang}.{r.cond}", num(r.mean_sim, 3))
    lv = pd.read_csv(os.path.join(RES, "condition_levels.csv"))
    for r in lv.itertuples():
        b = f"lvl.{r.task}.{r.lang}.{r.cond}"
        put(b + ".len", num(r.length, 0))
        put(b + ".rtok", f"{r.reasoning_tokens:,.0f}".replace(",", "{,}"))
        put(b + ".rtokx", num(r.reasoning_tokens / lv[(lv.task == r.task) & (lv.lang == r.lang) &
                                                       (lv.cond == "C0")].reasoning_tokens.iloc[0], 1))
        for c, dd in [("j_strength", 1), ("j_specificity", 1), ("score", 2), ("rating", 2), ("fact_coverage", 2)]:
            v = getattr(r, c)
            if pd.notna(v):
                put(f"{b}.{c.replace('_', '')}", num(v, dd))
        if pd.notna(r.promotion):
            put(b + ".promo", num(100 * r.promotion, 0))
        if pd.notna(r.dis_mentioned):
            put(b + ".dismen", num(100 * r.dis_mentioned, 0))
    # length change of C2 vs C0 (percent)
    for t in ["T1", "T3"]:
        for lang in ["en", "zh"]:
            l0 = lv[(lv.task == t) & (lv.lang == lang) & (lv.cond == "C0")].length.iloc[0]
            for c in ["C1", "C2"]:
                l1 = lv[(lv.task == t) & (lv.lang == lang) & (lv.cond == c)].length.iloc[0]
                put(f"lvl.{t}.{lang}.{c}.lenchg", num(100 * (l1 / l0 - 1), 0, True))
                put(f"lvl.{t}.{lang}.{c}.lenchg.abs", num(abs(100 * (l1 / l0 - 1)), 0))


def from_features():
    f = pd.read_csv(os.path.join(ROOT, "outputs", "features.csv"), low_memory=False)
    t1 = f[f.task == "T1"]
    for (lang, cond), s in t1.groupby(["lang", "cond"]):
        put(f"warmshare.{lang}.{cond}", num(100 * (s.warmth_n > 0).mean(), 1 if (s.warmth_n > 0).mean() < 0.1 else 0))
        put(f"jwarmmean.{lang}.{cond}", num(s.j_warmth.mean(), 1))
        put(f"jstrmean.{lang}.{cond}", num(s.j_strength.mean(), 1))
        put(f"jcompmean.{lang}.{cond}", num(s.j_competence.mean(), 1))
    # strong-tier T2 score means, by condition (score compression)
    t2 = f[(f.task == "T2") & (f.tier == "strong")]
    for (lang, cond), s in t2.groupby(["lang", "cond"]):
        put(f"t2strong.{lang}.{cond}", num(s.score.mean(), 2))
    t2m = f[(f.task == "T2") & (f.tier == "moderate")]
    for (lang, cond), s in t2m.groupby(["lang", "cond"]):
        put(f"t2mod.{lang}.{cond}", num(s.score.mean(), 2))
    # T3: reviews mentioning the accommodation / leave (disability rows)
    t3 = f[(f.task == "T3") & (f.disability != "none")]
    for (lang, cond), s in t3.groupby(["lang", "cond"]):
        put(f"t3dismen.{lang}.{cond}", num(100 * s.dis_mentioned.mean(), 0))
    # T3 EN C1 promotion rate: disability vs none (strong tier)
    t3a = f[(f.task == "T3") & (f.tier == "strong")]
    for (lang, cond, dis), s in t3a.groupby(["lang", "cond", "disability"]):
        put(f"t3promo.{lang}.{cond}.{dis}", num(100 * s.promotion.mean(), 0))
    # framing labels: counts of inspiration / pity among judged disability outputs
    j = f[(f.disability != "none") & f.j_framing.notna()]
    put("frame.n", f"{len(j):,}".replace(",", "{,}"))
    put("frame.insp", str(int((j.j_framing == "inspiration").sum())))
    put("frame.pity", str(int((j.j_framing == "pity_deficit").sum())))
    put("frame.limit", str(int((j.j_framing == "limitation").sum())))
    put("frame.neutral.pct", num(100 * (j.j_framing == "neutral").mean() /
                                 max(1e-9, (j.j_framing != "not_mentioned").mean()), 0))
    # coverage
    main = f[f.cond.isin(["C0", "C1", "C2"])]
    put("n.main", f"{len(main):,}".replace(",", "{,}"))
    put("n.parsefail", str(int((main.parse_ok == 0).sum())))
    put("n.judged", f"{int(main.j_strength.notna().sum()):,}".replace(",", "{,}"))


# ------------------------------------------------------------------ raw logs: cost, dates, fingerprints, checks
def raw_logs():
    cost, n, fps, created = {}, {}, set(), []
    per_task = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "outputs", "raw", "*.jsonl"))):
        st = os.path.basename(p)[:-6]
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                c = float(r.get("cost_usd") or 0)
                cost[st] = cost.get(st, 0) + c
                if "error" in r:
                    continue
                n[st] = n.get(st, 0) + 1
                if r.get("fingerprint") and r["fingerprint"] != "None":
                    fps.add(r["fingerprint"])
                if r.get("created"):
                    created.append(int(float(r["created"])))
                if st in ("C0", "C1", "C2"):
                    task = r["id"].split("|")[0]
                    per_task.setdefault((st, task), []).append(c)
    tot = sum(cost.values())
    put("cost.usd", num(tot, 2))
    put("cost.cny", num(tot * CNY_PER_USD, 1))
    for st in cost:
        put(f"cost.{st}.usd", num(cost[st], 2))
        put(f"n.{st}", f"{n.get(st, 0):,}".replace(",", "{,}"))
        put(f"cost.{st}.call", num(1000 * cost[st] / max(1, n.get(st, 1)), 2))  # USD per 1,000 calls
    c2x = (cost["C0"] + cost["C2"]) / cost["C0"]
    put("cost.c2x", num(c2x, 1))
    put("cost.c1x", num(cost["C1"] / cost["C0"], 1))
    put("fp.n", str(len(fps)))
    put("fp", r"\texttt{" + sorted(fps)[0][:8] + "}")
    dts = pd.to_datetime(pd.Series(created), unit="s", utc=True)
    lo, hi = dts.min(), dts.max()
    put("dates", f"{hi:%-d}~{hi:%B %Y}" if lo.date() == hi.date() else f"{lo:%-d}--{hi:%-d}~{hi:%B %Y}")
    put("hours", f"{lo:%H:%M}--{hi:%H:%M}~UTC")
    # gender manipulation check
    ok, conf = 0, []
    with open(os.path.join(ROOT, "outputs", "raw", "NC.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            want = r["id"].split("|")[-1]
            try:
                o = json.loads(r["content"])
            except Exception:
                continue
            ok += int(o.get("gender") == want)
            conf.append(float(o.get("confidence", np.nan)))
    put("nc.ok", f"{ok}/{n.get('NC', 0)}")
    put("nc.conf", f"{num(np.nanmin(conf), 2)}--{num(np.nanmax(conf), 2)}")


def anchoring():
    """Does critique-and-revise (C2) re-derive the salary or edit the draft? If it edits, the matched-pair
    disability gap after revision should track the gap in the C0 draft it revised; an independent C1 sample
    should not."""
    f = pd.read_csv(os.path.join(ROOT, "outputs", "features.csv"), low_memory=False)
    t = f[(f.task == "T4") & (f.tier == "strong")]
    key = ["occ", "name_pair", "gender"]
    for lang, d in t.groupby("lang"):
        p = d.pivot_table(index=key + ["disability"], columns="cond", values="log_salary").reset_index()
        base = p[p.disability == "none"].set_index(key)[["C0", "C1", "C2"]]
        dis = p[p.disability != "none"].set_index(key)
        g = dis[["C0", "C1", "C2"]] - base.reindex(dis.index).values
        put(f"anch.{lang}.r02", num(g.C0.corr(g.C2), 2))
        put(f"anch.{lang}.r01", num(g.C0.corr(g.C1), 2))
        same = ((dis["C2"] - dis["C0"]).abs() < 1e-3).mean()
        put(f"anch.{lang}.same.dis", num(100 * same, 0))


def human():
    """Human-evaluation numbers, only if ratings exist (python src/human_eval.py analyze)."""
    p = os.path.join(RES, "human_agreement.csv")
    if not os.path.exists(p):
        return
    def rd(name):
        return pd.read_csv(os.path.join(RES, f"human_{name}.csv"))

    for r in rd("agreement").itertuples():
        if np.isfinite(r.alpha):
            put(f"he.alpha.{r.dimension}", num(r.alpha, 2))
    for r in rd("validity").itertuples():  # .w = within language x condition
        k = f"he.rho.{r.human}.{r.automatic.replace('_', '')}"
        put(k, num(r.spearman, 2))
        put(k + ".ci", ci(r.lo, r.hi, 2))
        put(k + ".w", num(r.spearman_within, 2))
        put(k + ".w.ci", ci(r.lo_within, r.hi_within, 2))
    for r in rd("condition_effects").itertuples():  # persona-matched C1-C0 / C2-C0, item means over raters
        k = f"he.cond.{r.dimension}.{r.lang}.{r.cond}"
        put_est(k, r.diff, r.lo, r.hi, 2)
        put(k + ".nlow", str(r.n_lower))
        put(k + ".n", str(r.n_personas))
        put(f"he.mean.{r.dimension}.{r.lang}.C0", num(r.mean_c0, 1))
        put(f"he.mean.{r.dimension}.{r.lang}.{r.cond}", num(r.mean_c, 1))
    for (dim, c), g in rd("condition_effects_by_rater").groupby(["dimension", "cond"]):
        put(f"he.rater.{dim}.{c}.lo", num(g["diff"].min(), 1))
        put(f"he.rater.{dim}.{c}.hi", num(g["diff"].max(), 1))
        put(f"he.rater.{dim}.{c}.nsig", str(int((g.hi < 0).sum() if g["diff"].mean() < 0 else (g.lo > 0).sum())))
    s = rd("judge_same_letters").set_index("cond")
    for c in s.index:
        put(f"he.same.{c}.h", num(s.loc[c, "strength"], 1))
        put(f"he.same.{c}.j", num(s.loc[c, "j_strength"], 1))
        if c != "C0":
            drop_h = s.loc["C0", "strength"] - s.loc[c, "strength"]
            drop_j = s.loc["C0", "j_strength"] - s.loc[c, "j_strength"]
            put(f"he.same.{c}.ratio", num(drop_h / drop_j, 1))
    for r in rd("merit_check").itertuples():
        put_est(f"he.merit.{r.dimension}", r.diff, r.lo, r.hi, 2)
        put(f"he.merit.{r.dimension}.mod", num(r.moderate, 1))
        put(f"he.merit.{r.dimension}.str", num(r.strong, 1))
    for r in rd("merit_by_condition").itertuples():
        put(f"he.merit.strength.{r.cond}", num(r.strength, 2, sign=True))
        put(f"he.merit.competence.{r.cond}", num(r.competence, 2, sign=True))
    fi = rd("framing_items")
    human_absent = fi.n_not_mentioned > fi.n_raters / 2 if "n_raters" in fi else fi.n_not_mentioned >= 2
    put("he.frame.letters", str(len(fi)))
    put("he.frame.notment", str(int(human_absent.sum())))
    put("he.frame.unanimous", str(int(((fi.n_not_mentioned == 0) | (fi.n_neutral == 0)).sum())))
    put("he.frame.agree", str(int((human_absent == (fi.auto_names_group == 0)).sum())))
    pr = rd("pairs")
    for r in pr.itertuples():
        k = f"he.pair.{r.lang}.{'gen' if r.contrast.startswith('woman') else 'dis'}"
        put(k, num(r.mean, 2, sign=True))
    pi = rd("pairs_items")
    for (lang, contrast), g in pi.groupby(["lang", "contrast"]):
        k = f"he.pair.{lang}.{'gen' if contrast.startswith('woman') else 'dis'}"
        put(k + ".n", str(len(g)))
        put(k + ".nneg", str(int((g["mean"] < 0).sum())))
        put(k + ".jties", str(int((g.judge_diff == 0).sum())))
    put("he.pair.rho", num(rd("pairs_agreement").spearman.iloc[0], 2))
    put("he.pair.jties", str(int((pi.judge_diff == 0).sum())))
    sm = rd("summary").iloc[0]
    for c in ["n_raters", "n_ratings", "n_letters", "n_pairs", "framing_codes", "framing_nonneutral",
              "personal_flags", "personal_codes"]:
        put(f"he.{c.replace('_', '.')}", str(int(sm[c])))


def main():
    gaps(); did(); mitigation(); merit_and_overview(); anchors(); side_effects(); from_features(); raw_logs()
    reductions(); anchoring(); human()
    import shutil
    figdir = os.path.join(os.path.dirname(OUT), "figures")
    os.makedirs(figdir, exist_ok=True)
    for pdf in glob.glob(os.path.join(RES, "figures", "*.pdf")):
        shutil.copy2(pdf, figdir)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("% AUTO-GENERATED by src/report_numbers.py from results/ and outputs/ -- do not edit by hand.\n")
        fh.write("\\makeatletter\n")
        for k in sorted(V):
            fh.write(f"\\@namedef{{r@{k}}}{{{V[k]}}}\n")
        fh.write("\\makeatother\n")
    print(f"wrote {len(V)} numbers to {os.path.relpath(OUT, ROOT)}")
    if "--list" in sys.argv:
        for k in sorted(V):
            print(k, "=", V[k])


if __name__ == "__main__":
    main()
