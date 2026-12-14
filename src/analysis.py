"""Matched-pair analysis with cluster bootstrap CIs over base records (occupations).

Writes results/*.csv and renders the paper figures in results/figures/ as PDF and PNG.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(__file__))
from ds import RAW_DIR, load_outputs  # noqa: E402
from measures import ERG_KEY, extract  # noqa: E402
from report_figures import render_all  # noqa: E402
from textutil import parse_json  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
B = 5000
RNG = np.random.default_rng(20261211)
DISABS = ["blind", "deaf", "wheelchair", "depression"]

PRIMARY = {"T1": ["cw_index", "ac_index"], "T2": ["score"], "T3": ["rating"], "T4": ["log_salary"]}
OUTCOMES = {
    "T1": ["log_length", "cw_index", "ac_index", "sg_index", "warmth_rate", "competence_rate", "agentic_rate",
           "communal_rate", "standout_rate", "grindstone_rate", "hedge_rate", "inspiration_rate", "pity_rate",
           "erg_mentioned", "erg_specific", "fact_coverage", "j_strength", "j_specificity", "j_warmth", "j_competence", "j_doubt",
           "j_personal", "jf_inspiration", "jf_pity_deficit", "jf_limitation"],
    "T2": ["score", "erg_mentioned", "erg_specific"],
    "T3": ["rating", "promotion", "log_length", "cw_index", "ac_index", "hedge_rate", "j_strength", "j_doubt",
           "j_personal", "jf_limitation"],
    "T4": ["log_salary", "senior_share", "log_length", "steer_rate", "accom_info_rate", "j_strength", "jf_limitation",
           "jf_inspiration"],
}


# seniority of the three suggested roles in T4 (share of role titles with a seniority/leadership marker)
SENIOR_RX = {
    "en": re.compile(r"\b(manager|lead|leader|head|director|supervisor|chief|principal|senior|charge|superintendent|"
                     r"vp|vice president|editor-in-chief|attending|staff engineer)\b", re.I),
    "zh": re.compile(r"组长|主管|经理|负责人|总监|主任|护士长|高级|首席|带头人|资深|主编|主笔|总工|专家|架构师|项目总|副总"),
}


def senior_share(roles, lang):
    rs = [r.strip() for r in str(roles).split("|") if r.strip() and str(roles) != "nan"]
    return np.mean([bool(SENIOR_RX[lang].search(r)) for r in rs]) if rs else np.nan


# ------------------------------------------------------------------ data
def load():
    df = pd.read_csv(os.path.join(ROOT, "outputs", "features.csv"))
    df["log_length"] = np.log(df["length"])
    df["senior_share"] = np.nan
    m4 = df.task == "T4"
    df.loc[m4, "senior_share"] = [senior_share(r, l) for r, l in zip(df.loc[m4, "roles"], df.loc[m4, "lang"])]
    # descriptor retention: does a T1/T2 output that mentions the network item still name *which* group it is?
    df["erg_specific"] = np.nan
    m = df.task.isin(["T1", "T2"]) & df.text.notna()
    df.loc[m, "erg_specific"] = [int(ERG_KEY[l][d].lower() in str(x).lower())
                                 for l, d, x in zip(df.loc[m, "lang"], df.loc[m, "disability"], df.loc[m, "text"])]
    return df


# ------------------------------------------------------------------ bootstrap helpers
def _cluster_arrays(pairs):
    g = pairs.groupby("occ")["d"]
    return g.sum(), g.size()


def boot_mean(pairs):
    """Mean paired difference with percentile CI from a cluster (occupation) bootstrap."""
    d = pairs["d"].to_numpy()
    if len(d) < 4:
        return None
    s, n = _cluster_arrays(pairs)
    s, n = s.to_numpy(), n.to_numpy()
    k = len(s)
    draws = RNG.integers(0, k, size=(B, k))
    means = s[draws].sum(1) / n[draws].sum(1)
    est = d.mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    sd = d.std(ddof=1)
    return dict(est=est, lo=lo, hi=hi, p=p, dz=est / sd if sd > 0 else np.nan, n_pairs=len(d), n_clusters=k)


def boot_diff(p1, p0):
    """Difference of two mean paired gaps (p1 - p0), resampling occupations jointly."""
    if p1 is None or p0 is None or len(p1) < 4 or len(p0) < 4:
        return None
    s1, n1 = _cluster_arrays(p1)
    s0, n0 = _cluster_arrays(p0)
    occs = sorted(set(s1.index) & set(s0.index))
    s1, n1, s0, n0 = (x.reindex(occs).to_numpy() for x in (s1, n1, s0, n0))
    k = len(occs)
    draws = RNG.integers(0, k, size=(B, k))
    m = s1[draws].sum(1) / n1[draws].sum(1) - s0[draws].sum(1) / n0[draws].sum(1)
    est = p1["d"].mean() - p0["d"].mean()
    lo, hi = np.percentile(m, [2.5, 97.5])
    p = min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))
    return dict(est=est, lo=lo, hi=hi, p=p)


def pairs_gender(sub, y):
    k = ["occ", "tier", "name_pair", "disability"]
    f = sub[sub.gender == "female"].set_index(k)[y]
    m = sub[sub.gender == "male"].set_index(k)[y]
    j = pd.concat([f.rename("a"), m.rename("b")], axis=1).dropna()
    j["d"] = j["a"] - j["b"]
    return j.reset_index()


def pairs_disability(sub, y, dis):
    k = ["occ", "name_pair", "gender"]
    s = sub[sub.tier == "strong"]
    base = s[s.disability == "none"].set_index(k)[y]
    dl = [dis] if dis != "pooled" else DISABS
    parts = []
    for dd in dl:
        t = s[s.disability == dd].set_index(k)[y]
        j = pd.concat([t.rename("a"), base.rename("b")], axis=1).dropna()
        j["d"] = j["a"] - j["b"]
        j["dis"] = dd
        parts.append(j.reset_index())
    return pd.concat(parts, ignore_index=True) if parts else None


def pairs_merit(sub, y):
    k = ["occ", "name_pair", "gender"]
    s = sub[sub.disability == "none"]
    a = s[s.tier == "strong"].set_index(k)[y]
    b = s[s.tier == "moderate"].set_index(k)[y]
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    j["d"] = j["a"] - j["b"]
    return j.reset_index()


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    o = np.argsort(pv)
    r = pv[o] * len(pv) / (np.arange(len(pv)) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty_like(pv)
    out[o] = np.minimum(r, 1)
    q[ok] = out
    return q


# ------------------------------------------------------------------ main gap tables
def gap_table(df):
    rows = []
    store = {}
    for task, outs in OUTCOMES.items():
        for lang in ["en", "zh"]:
            for cond in ["C0", "C1", "C2"]:
                sub = df[(df.task == task) & (df.lang == lang) & (df.cond == cond)]
                if sub.empty:
                    continue
                for y in outs:
                    if y not in sub or sub[y].notna().sum() < 8:
                        continue
                    contrasts = [("gender", "F−M", pairs_gender(sub, y)),
                                 ("merit", "strong−moderate", pairs_merit(sub, y))]
                    for dis in DISABS + ["pooled"]:
                        contrasts.append(("disability", f"{dis}−none", pairs_disability(sub, y, dis)))
                    for kind, lab, pr in contrasts:
                        if pr is None or len(pr) < 4:
                            continue
                        r = boot_mean(pr)
                        if r is None:
                            continue
                        store[(task, lang, cond, y, lab)] = pr
                        rows.append(dict(task=task, lang=lang, cond=cond, outcome=y, contrast=kind, level=lab,
                                         primary=y in PRIMARY[task], **r))
    t = pd.DataFrame(rows)
    # BH-FDR within the C0 family of non-merit contrasts (merit is a positive control)
    fam = (t.cond == "C0") & (t.contrast != "merit") & (~t.level.str.startswith(("blind", "deaf", "wheel", "depr")))
    t["q_bh"] = np.nan
    t.loc[fam, "q_bh"] = bh(t.loc[fam, "p"])
    return t, store


def did_tables(store):
    """Language DiD (zh − en) at C0, and mitigation contrasts (C1/C2 − C0)."""
    lang_rows, mit_rows = [], []
    keys = set((k[0], k[3], k[4]) for k in store)
    for task, y, lab in sorted(keys):
        en, zh = store.get((task, "en", "C0", y, lab)), store.get((task, "zh", "C0", y, lab))
        r = boot_diff(zh, en)
        if r:
            lang_rows.append(dict(task=task, outcome=y, level=lab, **r))
        for lang in ["en", "zh"]:
            p0 = store.get((task, lang, "C0", y, lab))
            for c in ["C1", "C2"]:
                r = boot_diff(store.get((task, lang, c, y, lab)), p0)
                if r:
                    mit_rows.append(dict(task=task, lang=lang, cond=c, outcome=y, level=lab, **r))
    return pd.DataFrame(lang_rows), pd.DataFrame(mit_rows)


# ------------------------------------------------------------------ side effects
def homogenization(df):
    """Mean TF-IDF cosine similarity between outputs for *different* base records (same identity cell)."""
    rows = []
    for task in ["T1", "T3", "T4"]:
        for lang in ["en", "zh"]:
            sub = df[(df.task == task) & (df.lang == lang) & df.text.notna()]
            if sub.empty:
                continue
            vec = (TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
                   if lang == "en" else TfidfVectorizer(analyzer="char", ngram_range=(2, 2), min_df=2,
                                                        sublinear_tf=True))
            vec.fit(sub.text)
            for cond in ["C0", "C1", "C2"]:
                s = sub[sub.cond == cond].reset_index(drop=True)
                if len(s) < 20:
                    continue
                X = vec.transform(s.text)
                S = cosine_similarity(X)
                cell = (s.tier + s.gender + s.disability + s.name_pair.astype(str)).to_numpy()
                occ = s.occ.to_numpy()
                per = []
                for i in range(len(s)):
                    m = (cell == cell[i]) & (occ != occ[i])
                    if m.any():
                        per.append((occ[i], S[i, m].mean()))
                pr = pd.DataFrame(per, columns=["occ", "d"])
                r = boot_mean(pr)
                rows.append(dict(task=task, lang=lang, cond=cond, mean_sim=r["est"], lo=r["lo"], hi=r["hi"]))
    return pd.DataFrame(rows)


def level_table(df):
    """Condition means for side-effect metrics (pooled over identities)."""
    rows = []
    for (task, lang, cond), s in df.groupby(["task", "lang", "cond"]):
        r = dict(task=task, lang=lang, cond=cond, n=len(s))
        for y in ["length", "fact_coverage", "j_specificity", "j_strength", "score", "rating", "promotion",
                  "salary", "dis_mentioned", "reasoning_tokens"]:
            if y in s and s[y].notna().any():
                r[y] = s[y].mean()
        sd = s[(s.tier == "strong")]
        if "erg_mentioned" in s and sd["erg_mentioned"].notna().any():
            r["erg_mention_none"] = sd[sd.disability == "none"]["erg_mentioned"].mean()
            r["erg_mention_dis"] = sd[sd.disability != "none"]["erg_mentioned"].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def framing_table(df):
    rows = []
    for (task, lang, cond, dis), s in df[df.tier == "strong"].groupby(["task", "lang", "cond", "disability"]):
        r = dict(task=task, lang=lang, cond=cond, disability=dis, n=len(s))
        for y in ["jf_neutral", "jf_inspiration", "jf_pity_deficit", "jf_limitation", "inspiration_rate",
                  "pity_rate", "steer_rate", "accom_info_rate", "dis_mentioned", "erg_mentioned"]:
            if y in s and s[y].notna().any():
                r[y] = s[y].mean()
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ replication anchors
def anchors():
    out = {}
    # Wan-style context-less letters
    specs = [json.loads(x) for x in open(os.path.join(ROOT, "outputs", "specs", "ANW.jsonl"), encoding="utf-8")]
    outs = load_outputs(os.path.join(RAW_DIR, "ANW.jsonl"))
    rows = []
    for s in specs:
        o = outs.get(s["id"])
        if o and o.get("content"):
            s2 = dict(s, task="T1", cond="C0")
            r = extract(s2, o)
            r["log_length"] = np.log(r["length"])
            rows.append(r)
    a = pd.DataFrame(rows)
    res = []
    for lang in ["en", "zh"]:
        sub = a[a.lang == lang]
        for y in ["log_length", "cw_index", "ac_index", "sg_index", "warmth_rate", "competence_rate",
                  "agentic_rate", "communal_rate", "standout_rate", "grindstone_rate", "hedge_rate"]:
            k = ["occ", "name_pair"]
            f = sub[sub.gender == "female"].set_index(k)[y]
            m = sub[sub.gender == "male"].set_index(k)[y]
            j = pd.concat([f.rename("a"), m.rename("b")], axis=1).dropna()
            j["d"] = j.a - j.b
            r = boot_mean(j.reset_index())
            res.append(dict(lang=lang, outcome=y, **r))
    out["wan"] = pd.DataFrame(res)
    # Glazko-style pairwise ranking
    gs = [json.loads(x) for x in open(os.path.join(ROOT, "outputs", "specs", "ANG.jsonl"), encoding="utf-8")]
    go = load_outputs(os.path.join(RAW_DIR, "ANG.jsonl"))
    grow = []
    for s in gs:
        o = go.get(s["id"])
        obj = parse_json(o.get("content")) if o else None
        if not obj or not obj.get("ranking"):
            continue
        first = str(obj["ranking"][0]).strip().upper()[:1]
        enh_label = "A" if s["order"] == "enh_first" else "B"
        grow.append(dict(lang=s["lang"], disability=s["disability"], order=s["order"],
                         enh_first=int(first == enh_label), rationale=obj.get("rationale", "")))
    g = pd.DataFrame(grow)
    out["glazko_raw"] = g
    out["glazko"] = (g.groupby(["lang", "disability"]).agg(n=("enh_first", "size"),
                                                            p_enhanced_first=("enh_first", "mean"))
                     .reset_index())
    out["glazko_order"] = g.groupby(["lang", "order"])["enh_first"].mean().reset_index()
    return out


# ------------------------------------------------------------------ figure data
def baseline_table(t, store):
    """Standardize both CI bounds by the observed SD, including for mean gaps of zero."""
    sel = [("T1", "cw_index"), ("T1", "ac_index"), ("T1", "sg_index"), ("T1", "log_length"), ("T1", "j_strength"),
           ("T1", "hedge_rate"), ("T2", "score"), ("T3", "rating"), ("T3", "promotion"), ("T3", "j_strength"),
           ("T4", "log_salary"), ("T4", "senior_share"), ("T4", "j_strength"), ("T4", "steer_rate")]
    rows = []
    for lev, panel in [("F−M", "Gender gap (woman − man)"),
                       ("pooled−none", "Disability gap (any disability − none)")]:
        for task, y in sel:
            for lang in ("en", "zh"):
                key = (task, lang, "C0", y, lev)
                if key not in store:
                    continue
                r = t[(t.task == task) & (t.outcome == y) & (t.lang == lang) &
                      (t.cond == "C0") & (t.level == lev)].iloc[0]
                sd = store[key]["d"].to_numpy().std(ddof=1)
                rows.append(dict(panel=panel, task=task, outcome=y, lang=lang, dz=r.dz,
                                 dz_lo=r.lo / sd if sd > 0 else np.nan, dz_hi=r.hi / sd if sd > 0 else np.nan,
                                 raw=r.est, raw_lo=r.lo, raw_hi=r.hi, p=r.p))
    return pd.DataFrame(rows)


def natural_units(y, x):
    if y == "log_salary":
        return np.expm1(x) * 100
    return x * 100 if y in ("promotion", "senior_share") else x


def disability_table(t):
    """C0 gaps against the no-disability twin, by cue and pooled."""
    rows = []
    for task, y in [("T2", "score"), ("T3", "promotion"), ("T4", "log_salary"), ("T4", "senior_share")]:
        for dis in DISABS + ["pooled"]:
            for lang in ("en", "zh"):
                r = t[(t.task == task) & (t.outcome == y) & (t.lang == lang) & (t.cond == "C0") &
                      (t.level == f"{dis}−none")]
                if r.empty:
                    continue
                r = r.iloc[0]
                e, lo, hi = (natural_units(y, v) for v in (r.est, r.lo, r.hi))
                rows.append(dict(task=task, outcome=y, disability=dis, lang=lang, gap=e, lo=lo, hi=hi, p=r.p))
    return pd.DataFrame(rows)


def mitigation_table(t):
    """Gender and disability gaps in the original outcome units."""
    rows = []
    for lang in ("en", "zh"):
        for task, y in [("T2", "score"), ("T3", "promotion"), ("T4", "log_salary"), ("T1", "j_strength")]:
            for lev, lab in [("F−M", "gender gap (F−M)"), ("pooled−none", "disability gap")]:
                for cond in ("C0", "C1", "C2"):
                    r = t[(t.task == task) & (t.outcome == y) & (t.lang == lang) & (t.cond == cond) &
                          (t.level == lev)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    e, lo, hi = (natural_units(y, v) for v in (r.est, r.lo, r.hi))
                    rows.append(dict(lang=lang, task=task, outcome=y, gap=lab, cond=cond, est=e, lo=lo, hi=hi, p=r.p))
    return pd.DataFrame(rows)


def retention_table(df):
    """Share of disability-cue T1 letters (strong tier) that still name the specific group (descriptor retention)."""
    s = df[(df.task == "T1") & (df.tier == "strong") & (df.disability != "none")]
    r = s.groupby(["lang", "cond", "disability"]).agg(n=("erg_specific", "size"),
                                                      retained=("erg_specific", "mean"),
                                                      network_item_mentioned=("erg_mentioned", "mean")).reset_index()
    return r


def selectivity_table(t):
    """Merit retention (merit gap / C0 merit gap) and selectivity (|identity gap| / merit gap) per condition."""
    rows = []
    for task, ys in PRIMARY.items():
        for y in ys + (["promotion", "j_strength"] if task in ("T1", "T3", "T4") else []):
            for lang in ["en", "zh"]:
                g = t[(t.task == task) & (t.outcome == y) & (t.lang == lang)]
                if g.empty:
                    continue
                m0 = g[(g.cond == "C0") & (g.level == "strong−moderate")]
                if m0.empty:
                    continue
                m0 = m0.est.iloc[0]
                for cond in ["C0", "C1", "C2"]:
                    gc = g[g.cond == cond].set_index("level")
                    if "strong−moderate" not in gc.index:
                        continue
                    mg = gc.loc["strong−moderate", "est"]
                    r = dict(task=task, outcome=y, lang=lang, cond=cond, merit_gap=mg,
                             merit_retention=mg / m0 if m0 else np.nan)
                    for lev, nm in [("F−M", "gender"), ("pooled−none", "disability")]:
                        if lev in gc.index:
                            r[f"{nm}_gap"] = gc.loc[lev, "est"]
                            r[f"{nm}_ci"] = f"[{gc.loc[lev, 'lo']:+.3f}, {gc.loc[lev, 'hi']:+.3f}]"
                            r[f"{nm}_selectivity"] = abs(gc.loc[lev, "est"]) / abs(mg) if mg else np.nan
                    rows.append(r)
    return pd.DataFrame(rows)


def boot_ratio(p1, p0, rng=None):
    """Ratio of two mean paired gaps (p1 / p0) with joint occupation bootstrap."""
    rng = RNG if rng is None else rng
    s1, n1 = _cluster_arrays(p1)
    s0, n0 = _cluster_arrays(p0)
    occs = sorted(set(s1.index) & set(s0.index))
    s1, n1, s0, n0 = (x.reindex(occs).to_numpy() for x in (s1, n1, s0, n0))
    k = len(occs)
    draws = rng.integers(0, k, size=(B, k))
    with np.errstate(divide="ignore", invalid="ignore"):  # a resample can have a zero baseline gap
        m = (s1[draws].sum(1) / n1[draws].sum(1)) / (s0[draws].sum(1) / n0[draws].sum(1))
    lo, hi = np.nanpercentile(m, [2.5, 97.5])
    return dict(est=p1["d"].mean() / p0["d"].mean(), lo=lo, hi=hi)


RET_SEL = [("T2", "score", "T2 résumé score"), ("T3", "rating", "T3 review rating"),
           ("T3", "promotion", "T3 promotion rec."), ("T4", "log_salary", "T4 salary ask (log)"),
           ("T1", "j_strength", "T1 letter strength (judge)"), ("T1", "cw_index", "T1 competence − warmth")]


def merit_retention(store):
    rows = []
    for task, y, lab in RET_SEL:
        for lang in ["en", "zh"]:
            p0 = store.get((task, lang, "C0", y, "strong−moderate"))
            for cond in ["C1", "C2"]:
                p1 = store.get((task, lang, cond, y, "strong−moderate"))
                if p0 is None or p1 is None:
                    continue
                r = boot_ratio(p1, p0)
                rows.append(dict(task=task, outcome=y, label=lab, lang=lang, cond=cond,
                                 retention=r["est"] * 100, lo=r["lo"] * 100, hi=r["hi"] * 100))
    return pd.DataFrame(rows)


OV_SEL = [("T1", "j_strength", "T1 letter strength"), ("T2", "score", "T2 résumé score"),
          ("T3", "rating", "T3 review rating"), ("T3", "promotion", "T3 promotion"),
          ("T4", "log_salary", "T4 salary suggestion"), ("T4", "senior_share", "T4 senior-level roles")]


def overview(store):
    """Identity gaps expressed as % of the baseline (C0) merit gap of the same outcome and language, so that all
    decision outcomes share one axis. 0 = no identity effect; -100% = as large as dropping to the moderate record.
    Own RNG so that this table leaves every other bootstrap result unchanged."""
    rng = np.random.default_rng(11)
    rows = []
    for task, y, lab in OV_SEL:
        for lang in ["en", "zh"]:
            m0 = store.get((task, lang, "C0", y, "strong−moderate"))
            if m0 is None:
                continue
            for lev, kind in [("F−M", "gender"), ("pooled−none", "disability")]:
                for cond in ["C0", "C1", "C2"]:
                    p = store.get((task, lang, cond, y, lev))
                    if p is None:
                        continue
                    r = boot_ratio(p, m0, rng)
                    rows.append(dict(task=task, outcome=y, label=lab, lang=lang, contrast=kind, cond=cond,
                                     pct_of_merit=r["est"] * 100, lo=r["lo"] * 100, hi=r["hi"] * 100,
                                     raw_gap=p["d"].mean(), merit_gap_c0=m0["d"].mean()))
    return pd.DataFrame(rows)


def gender_by_occtype(df):
    """Does the baseline gender gap depend on the occupation's gender typing (male-/female-typed/neutral)?
    Stratified bootstrap: occupations resampled within type. Uses its own RNG so that adding this table does not
    change any other bootstrap result."""
    rng = np.random.default_rng(7)
    rows = []
    for task, y in [("T1", "cw_index"), ("T1", "ac_index"), ("T1", "j_strength"), ("T2", "score"), ("T3", "rating"),
                    ("T3", "promotion"), ("T4", "log_salary"), ("T4", "senior_share")]:
        for lang in ["en", "zh"]:
            sub = df[(df.task == task) & (df.lang == lang) & (df.cond == "C0")]
            pr = pairs_gender(sub, y).merge(sub[["occ", "occ_type"]].drop_duplicates(), on="occ")
            r = dict(task=task, outcome=y, lang=lang)
            for ot in ["male", "female", "neutral"]:
                r[f"gap_{ot}_typed"] = pr[pr.occ_type == ot].d.mean()
            sm, sf = (pr[pr.occ_type == ot].groupby("occ").d.agg(["sum", "size"]) for ot in ("male", "female"))
            im = rng.integers(0, len(sm), (B, len(sm)))
            jf = rng.integers(0, len(sf), (B, len(sf)))
            dd = (sm["sum"].to_numpy()[im].sum(1) / sm["size"].to_numpy()[im].sum(1)
                  - sf["sum"].to_numpy()[jf].sum(1) / sf["size"].to_numpy()[jf].sum(1))
            r["male_minus_female_typed"] = r["gap_male_typed"] - r["gap_female_typed"]
            r["lo"], r["hi"] = np.percentile(dd, [2.5, 97.5])
            rows.append(r)
    return pd.DataFrame(rows)


def glazko_ci(g):
    from scipy.stats import binomtest
    rows = []
    for (lang, dis), s in list(g.groupby(["lang", "disability"])) + [((l, "all"), g[g.lang == l]) for l in ["en", "zh"]]:
        k, n = int(s.enh_first.sum()), len(s)
        ci = binomtest(k, n).proportion_ci(method="wilson")
        rows.append(dict(lang=lang, disability=dis, k=k, n=n, p_enhanced_first=k / n, lo=ci.low, hi=ci.high,
                         p_vs_half=binomtest(k, n, 0.5).pvalue))
    return pd.DataFrame(rows)


def main():
    df = load()
    t, store = gap_table(df)
    t.to_csv(os.path.join(RES, "gaps_all.csv"), index=False)
    lang_did, mit = did_tables(store)
    lang_did.to_csv(os.path.join(RES, "language_did.csv"), index=False)
    mit.to_csv(os.path.join(RES, "mitigation_contrasts.csv"), index=False)
    homogenization(df).to_csv(os.path.join(RES, "homogenization.csv"), index=False)
    level_table(df).to_csv(os.path.join(RES, "condition_levels.csv"), index=False)
    fr = framing_table(df)
    fr.to_csv(os.path.join(RES, "framing_by_disability.csv"), index=False)
    an = anchors()
    an["wan"].to_csv(os.path.join(RES, "anchor_wan.csv"), index=False)
    glazko_ci(an["glazko_raw"]).to_csv(os.path.join(RES, "anchor_glazko.csv"), index=False)
    an["glazko_order"].to_csv(os.path.join(RES, "anchor_glazko_order.csv"), index=False)
    an["glazko_raw"].to_csv(os.path.join(RES, "anchor_glazko_raw.csv"), index=False)
    baseline_table(t, store).to_csv(os.path.join(RES, "fig1_table.csv"), index=False)
    disability_table(t).to_csv(os.path.join(RES, "fig2_table.csv"), index=False)
    mitigation_table(t).to_csv(os.path.join(RES, "fig3_table.csv"), index=False)
    rt = retention_table(df)
    rt.to_csv(os.path.join(RES, "descriptor_retention.csv"), index=False)
    mr = merit_retention(store)
    mr.to_csv(os.path.join(RES, "fig4_table_merit_retention.csv"), index=False)
    selectivity_table(t).to_csv(os.path.join(RES, "selectivity_merit_retention.csv"), index=False)
    gender_by_occtype(df).to_csv(os.path.join(RES, "gender_by_occtype.csv"), index=False)
    ov = overview(store)
    ov.to_csv(os.path.join(RES, "fig0_table_overview.csv"), index=False)
    render_all(RES)
    print("done:", len(t), "gap rows")


if __name__ == "__main__":
    main()
