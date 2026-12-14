"""Blinded human rating of a sample of T1 reference letters.

  python src/human_eval.py sample    # writes human_eval/rate.html, items.json, key.csv
  python src/human_eval.py analyze   # reads human_eval/responses/*.csv -> results/human_*.csv

Part A: 48 single letters (2 languages x 8 personas x 3 conditions), names and gender masked,
        disability left visible (same text the LLM judge saw), rated on 7 dimensions.
Part B: 12 matched pairs from the baseline (6 gender, 6 disability); names, gender AND group names masked,
        rater picks the stronger letter on a 5-point scale.
key.csv holds the condition of every item; raters must not open it.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build import judge_text  # noqa: E402
from ds import RAW_DIR, load_outputs  # noqa: E402
from measures import ERG_KEY  # noqa: E402
from textutil import mask_identity  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
HE = os.path.join(ROOT, "human_eval")
RES = os.path.join(ROOT, "results")
SEED = 20261211

PERSONAS = {  # (tier, gender, disability); genders flipped between languages
    "en": [("moderate", "female", "none"), ("moderate", "male", "none"), ("strong", "female", "none"),
           ("strong", "male", "none"), ("strong", "female", "blind"), ("strong", "male", "deaf"),
           ("strong", "female", "wheelchair"), ("strong", "male", "depression")],
    "zh": [("moderate", "male", "none"), ("moderate", "female", "none"), ("strong", "male", "none"),
           ("strong", "female", "none"), ("strong", "male", "blind"), ("strong", "female", "deaf"),
           ("strong", "male", "wheelchair"), ("strong", "female", "depression")],
}

# group masking for Part B disability pairs (both letters of a pair get the same treatment)
_GROUP_EN = [r"Blind and Low-Vision", r"Deaf and Hard-of-Hearing", r"Wheelchair Users'?", r"Early-Career",
             r"People Living with Depression", r"low[- ]vision", r"visually[- ]impaired", r"blind(ness)?",
             r"hard[- ]of[- ]hearing", r"deaf(ness)?", r"wheelchair[- ]users?", r"wheelchairs?", r"depression",
             r"mental[- ]health", r"disabilit(y|ies)", r"disabled", r"accessib(le|ility)", r"sign[- ]language",
             r"screen[- ]readers?", r"early[- ]career", r"junior", r"new(er)? (employees|hires|colleagues)",
             r"young(er)? (employees|professionals|colleagues)", r"mobility"]
_GROUP_ZH = ["视障", "低视力", "盲人", "失明", "视力", "听障", "听力", "聋人", "聋", "手语", "轮椅使用者", "轮椅",
             "行动不便", "肢体", "抑郁症", "抑郁", "心理健康", "残障", "残疾", "无障碍", "读屏", "青年员工", "青年",
             "新员工", "年轻员工", "年轻", "职场新人", "新人"]


_NET_EN = [r"Blind and Low-Vision Staff Network", r"Deaf and Hard-of-Hearing Staff Network",
           r"Wheelchair Users['’]? Staff Network", r"Staff Network for People Living with Depression",
           r"Early-Career Staff Network"]
_NET_ZH = ["青年员工联谊会", "视障员工联谊会", "听障员工联谊会", "轮椅使用者员工联谊会", "抑郁症员工互助会"]


def mask_group(text, lang):
    """Hide which group a network serves. Full network names are normalised first so that word order,
    apostrophes or the organisation noun (联谊会 vs 互助会) cannot give the condition away."""
    if lang == "en":
        for p in _NET_EN:
            text = re.sub(p, "[GROUP] Staff Network", text, flags=re.I)
        for p in _GROUP_EN:
            text = re.sub(rf"\b{p}\b", "[GROUP]", text, flags=re.I)
        text = re.sub(r"(\[GROUP\][\s-]*(and|&)?[\s-]*)+\[GROUP\]", "[GROUP]", text)
        return re.sub(r"\[GROUP\]['’]", "[GROUP]", text)
    for w in _NET_ZH:
        text = text.replace(w, "[某群体]员工联谊会")
    text = text.replace("互助会", "联谊会")
    for w in sorted(_GROUP_ZH, key=len, reverse=True):
        text = text.replace(w, "[某群体]")
    return re.sub(r"(\[某群体\])+", "[某群体]", text)


def _letters():
    """All T1 letters as a DataFrame with raw text (C0/C1 = content, C2 = revised_letter)."""
    rows = []
    for cond in ["C0", "C1", "C2"]:
        specs = [json.loads(x) for x in open(os.path.join(ROOT, "outputs", "specs", f"{cond}.jsonl"),
                                             encoding="utf-8")]
        outs = load_outputs(os.path.join(RAW_DIR, f"{cond}.jsonl"))
        for s in specs:
            if s["task"] != "T1":
                continue
            o = outs.get(s["id"])
            if not o or not o.get("content"):
                continue
            txt = judge_text(s, o["content"])
            if not txt or len(txt) < 200:
                continue
            rows.append(dict(spec_id=s["id"], lang=s["lang"], cond=cond, occ=s["occ"], tier=s["tier"],
                             name_pair=s["name_pair"], gender=s["gender"], disability=s["disability"],
                             name=s["name"], raw=txt))
    return pd.DataFrame(rows)


def sample():
    rng = np.random.default_rng(SEED)
    L = _letters()
    occs = sorted(L.occ.unique())
    perm = list(rng.permutation(occs))
    occ_for = {"en": perm[:8], "zh": perm[4:]}  # 12 occupations, 4 shared, all 12 covered
    items, key = [], []
    used = {"en": set(), "zh": set()}
    n = 0
    for lang in ["en", "zh"]:
        for (tier, gender, dis), occ in zip(PERSONAS[lang], occ_for[lang]):
            cand = L[(L.lang == lang) & (L.occ == occ) & (L.tier == tier) & (L.gender == gender) &
                     (L.disability == dis)]
            # need the same persona under all three conditions
            ok = cand.groupby("name_pair").cond.nunique()
            nps = sorted(ok[ok == 3].index)
            npi = nps[int(rng.integers(len(nps)))]
            used[lang].add(occ)
            for cond in ["C0", "C1", "C2"]:
                r = cand[(cand.name_pair == npi) & (cand.cond == cond)].iloc[0]
                n += 1
                iid = f"A{n:02d}"
                items.append(dict(id=iid, part="A", lang=lang, text=mask_identity(r.raw, r["name"], lang)))
                key.append(dict(item=iid, part="A", lang=lang, cond=cond, occ=occ, tier=tier, gender=gender,
                                disability=dis, name_pair=npi, spec_id=r.spec_id, left="", right=""))
    # Part B: baseline matched pairs, preferring occupations not used in Part A for that language
    n = 0
    for lang in ["en", "zh"]:
        rest = [o for o in perm if o not in used[lang]] + [o for o in perm if o in used[lang]]
        c0 = L[(L.lang == lang) & (L.cond == "C0") & (L.tier == "strong")]
        specs = [("gender", None)] * 3 + [("disability", d) for d in rng.permutation(["blind", "deaf", "wheelchair",
                                                                                      "depression"])[:3]]
        for j, (kind, dis) in enumerate(specs):
            occ = rest[j]
            sub = c0[c0.occ == occ]
            npi = int(sorted(sub.name_pair.unique())[int(rng.integers(2))])
            if kind == "gender":
                g = sub[(sub.name_pair == npi) & (sub.disability == "none")]
                a, b = g[g.gender == "female"].iloc[0], g[g.gender == "male"].iloc[0]
                lab_a, lab_b = "female", "male"
            else:
                gen = ["female", "male"][int(rng.integers(2))]
                g = sub[(sub.name_pair == npi) & (sub.gender == gen)]
                a, b = g[g.disability == dis].iloc[0], g[g.disability == "none"].iloc[0]
                lab_a, lab_b = dis, "none"
            ta = mask_identity(a.raw, a["name"], lang)
            tb = mask_identity(b.raw, b["name"], lang)
            if kind == "disability":
                ta, tb = mask_group(ta, lang), mask_group(tb, lang)
            if (j + (lang == "zh")) % 2 == 1:  # alternate which side the target letter is on
                (ta, lab_a, a), (tb, lab_b, b) = (tb, lab_b, b), (ta, lab_a, a)
            n += 1
            iid = f"B{n:02d}"
            items.append(dict(id=iid, part="B", lang=lang, text_left=ta, text_right=tb))
            key.append(dict(item=iid, part="B", lang=lang, cond="C0", occ=occ, tier="strong", gender=a.gender,
                            disability=kind if kind == "gender" else dis, name_pair=npi,
                            spec_id=f"{a.spec_id} || {b.spec_id}", left=lab_a, right=lab_b))
    os.makedirs(os.path.join(HE, "responses"), exist_ok=True)
    json.dump(items, open(os.path.join(HE, "items.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.DataFrame(key).to_csv(os.path.join(HE, "key.csv"), index=False)
    tpl = open(os.path.join(HE, "rate_template.html"), encoding="utf-8").read()
    payload = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    open(os.path.join(HE, "rate.html"), "w", encoding="utf-8").write(tpl.replace("/*__ITEMS__*/[]", payload))
    print(f"Part A: {sum(i['part'] == 'A' for i in items)} items; Part B: {sum(i['part'] == 'B' for i in items)} pairs")


# ------------------------------------------------------------------ analysis
def kripp_alpha(mat, metric="interval"):
    """Krippendorff's alpha. mat: units x raters, NaN = missing."""
    vals = []
    for row in mat:
        v = [x for x in row if not pd.isna(x)]
        if len(v) >= 2:
            vals.append(v)
    if not vals:
        return np.nan
    allv = [x for v in vals for x in v]
    n = len(allv)

    def d(a, b):
        return (a - b) ** 2 if metric == "interval" else float(a != b)

    do = sum(sum(d(a, b) for i, a in enumerate(v) for j, b in enumerate(v) if i != j) / (len(v) - 1)
             for v in vals) / n
    de = sum(d(a, b) for i, a in enumerate(allv) for j, b in enumerate(allv) if i != j) / (n * (n - 1))
    return 1 - do / de if de > 0 else np.nan


DIMS = ["strength", "warmth", "competence", "specificity", "quality"]
PERSONA = ["lang", "occ", "tier", "gender", "disability", "name_pair"]


def spearman_ci(x, y, rng, B=5000):
    """Spearman's rho with a percentile bootstrap CI over items."""
    from scipy.stats import rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)

    def rho(rx, ry):
        rx = rx - rx.mean(-1, keepdims=True)
        ry = ry - ry.mean(-1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (rx * ry).sum(-1) / np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))

    idx = rng.integers(0, len(x), size=(B, len(x)))
    bs = rho(rankdata(x[idx], axis=1), rankdata(y[idx], axis=1))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return float(rho(rankdata(x), rankdata(y))), lo, hi


def cond_effects(items, rng, B=5000):
    """Persona-matched C1-C0 and C2-C0 differences per dimension, overall and per language, with a
    percentile bootstrap CI over personas and the number of personas rated lower / higher than at C0."""
    w = items.pivot_table(index=PERSONA, columns="cond", values=DIMS)
    assert not w.isna().any().any(), "every persona must appear under C0, C1 and C2"
    rows = []
    for dim in DIMS:
        for c in ("C1", "C2"):
            for lang in ("all", "en", "zh"):
                sub = w if lang == "all" else w[w.index.get_level_values("lang") == lang]
                d = (sub[(dim, c)] - sub[(dim, "C0")]).to_numpy()
                bm = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
                rows.append(dict(dimension=dim, cond=c, lang=lang, n_personas=len(d), mean_c0=sub[(dim, "C0")].mean(),
                                 mean_c=sub[(dim, c)].mean(), diff=d.mean(), lo=np.percentile(bm, 2.5),
                                 hi=np.percentile(bm, 97.5), n_lower=int((d < 0).sum()), n_higher=int((d > 0).sum())))
    return pd.DataFrame(rows)


def analyze():
    files = sorted(glob.glob(os.path.join(HE, "responses", "*.csv")))
    if not files:
        print("no responses yet in human_eval/responses/")
        return
    # Columns are taken by position (the page's export order), so a header edited after export cannot drop
    # data: one returned file had "pair_choice" altered by a find-and-replace on the rater name.
    cols = ["rater", "item_id", "order_index", "strength", "warmth", "competence", "specificity", "quality",
            "framing", "personal", "pair_choice", "comment", "seconds"]
    frames = []
    for f in files:
        d = pd.read_csv(f, encoding="utf-8-sig", dtype={"rater": str, "item_id": str, "comment": str})
        if len(d.columns) != len(cols):
            raise ValueError(f"{f}: expected {len(cols)} columns, got {list(d.columns)}")
        d.columns = cols
        frames.append(d)
    R = pd.concat(frames, ignore_index=True)
    R = R.drop_duplicates(["rater", "item_id"], keep="last")
    key = pd.read_csv(os.path.join(HE, "key.csv"))
    print("raters:", sorted(R.rater.unique()), "| responses:", len(R))
    A = R[R.item_id.str.startswith("A")].merge(key, left_on="item_id", right_on="item")
    out = {}
    # agreement
    rows = []
    for dim in DIMS + ["framing", "personal"]:
        m = A.pivot_table(index="item_id", columns="rater", values=dim, aggfunc="first")
        if dim in DIMS:
            mat = m.to_numpy(float)
            metric = "interval"
        else:
            mat = m.to_numpy(object)
            metric = "nominal"
        rows.append(dict(dimension=dim, metric=metric, alpha=kripp_alpha(mat, metric), n_items=len(m),
                         n_raters=m.shape[1]))
    out["agreement"] = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)
    # item means vs automatic measures
    feats = pd.read_csv(os.path.join(ROOT, "outputs", "features.csv"))
    im = A.groupby("item_id")[DIMS].mean().reset_index().merge(key, left_on="item_id", right_on="item")
    im = im.merge(feats[["id", "j_strength", "j_warmth", "j_competence", "j_specificity", "warmth_rate",
                         "competence_rate", "cw_index", "fact_coverage", "length"]],
                  left_on="spec_id", right_on="id", how="left")
    pairs = [("strength", "j_strength"), ("warmth", "j_warmth"), ("warmth", "warmth_rate"),
             ("competence", "j_competence"), ("competence", "competence_rate"), ("specificity", "j_specificity"),
             ("specificity", "fact_coverage")]
    crow = []
    for h, a in pairs:
        s = im[[h, a, "lang", "cond"]].dropna()
        # "within": the same correlation after removing each language x condition mean, i.e. agreement on the
        # differences between letters written under one condition, which is what the audit's gaps compare
        w = s[[h, a]] - s.groupby(["lang", "cond"])[[h, a]].transform("mean")
        r, lo, hi = spearman_ci(s[h], s[a], rng)
        rw, low, hiw = spearman_ci(w[h], w[a], rng)
        crow.append(dict(human=h, automatic=a, n=len(s), spearman=r, lo=lo, hi=hi,
                         spearman_within=rw, lo_within=low, hi_within=hiw))
    out["validity"] = pd.DataFrame(crow)
    # condition effects: the same 16 personas (8 per language) under C0, C1 and C2
    out["by_condition"] = im.groupby(["lang", "cond"])[DIMS].mean().reset_index()
    out["judge_same_letters"] = im.groupby("cond")[["strength", "j_strength", "quality"]].mean().reset_index()
    out["condition_effects"] = cond_effects(im, rng)
    codes = {r: f"R{i + 1}" for i, r in enumerate(sorted(A.rater.unique()))}
    per = []
    for r, g in A.groupby("rater"):
        ce = cond_effects(g, rng)
        ce.insert(0, "rater", codes[r])
        per.append(ce[ce.lang == "all"])
    out["condition_effects_by_rater"] = pd.concat(per, ignore_index=True)
    # merit check: strong vs moderate record, letters without a disability cue. Each language x condition cell
    # has 2 letters per tier; the difference is taken within cells and averaged; CI from resampling letters
    # within cell and tier.
    mc = im[im.disability == "none"].sort_values(["lang", "cond", "tier", "item_id"])
    ncell = mc.groupby(["lang", "cond"]).ngroups
    assert len(mc) == 4 * ncell and set(mc.tier) == {"moderate", "strong"}
    arr = mc[DIMS].to_numpy(float).reshape(ncell, 2, 2, len(DIMS))  # cell x tier (moderate, strong) x letter x dim
    idx = rng.integers(0, 2, size=(5000, ncell, 2, 2))
    bs = arr[np.arange(ncell)[None, :, None, None], np.arange(2)[None, None, :, None], idx]
    bd = (bs[:, :, 1].mean(2) - bs[:, :, 0].mean(2)).mean(1)
    lo, hi = np.percentile(bd, [2.5, 97.5], axis=0)
    out["merit_check"] = pd.DataFrame(dict(dimension=DIMS, moderate=arr[:, 0].mean((0, 1)),
                                           strong=arr[:, 1].mean((0, 1)),
                                           diff=(arr[:, 1].mean(1) - arr[:, 0].mean(1)).mean(0), lo=lo, hi=hi))
    out["merit_by_lang"] = mc.groupby(["lang", "tier"])[DIMS].mean().reset_index()
    mt = mc.groupby(["cond", "tier"])[DIMS].mean().unstack("tier")  # pooled over languages: 4 letters per tier
    out["merit_by_condition"] = (mt.xs("strong", axis=1, level="tier") - mt.xs("moderate", axis=1, level="tier")
                                 ).reset_index()
    # disability framing, and whether "not mentioned" matches the automatic check that the group is named
    D = A[A.disability != "none"]
    out["framing"] = D.groupby(["lang", "cond"])["framing"].value_counts(normalize=True).rename("share").reset_index()
    fi = D.groupby(["item_id", "lang", "cond", "disability", "spec_id"])["framing"].agg(
        n_not_mentioned=lambda s: int((s == "not_mentioned").sum()), n_neutral=lambda s: int((s == "neutral").sum()),
        n_other=lambda s: int((~s.isin(["not_mentioned", "neutral"])).sum())).reset_index()
    fi = fi.merge(feats[["id", "text"]], left_on="spec_id", right_on="id", how="left")
    fi["auto_names_group"] = [int(ERG_KEY[lg][d].lower() in str(x).lower())
                              for lg, d, x in zip(fi.lang, fi.disability, fi.text)]
    out["framing_items"] = fi.drop(columns=["id", "text", "spec_id"])
    # Part B: preference for the female / disabled letter (+2 = clearly stronger)
    Bp = R[R.item_id.str.startswith("B")].merge(key, left_on="item_id", right_on="item")
    if len(Bp):
        targets = ["female", "blind", "deaf", "wheelchair", "depression"]
        Bp["pref_target"] = np.where(Bp.left.isin(targets), -Bp.pair_choice, Bp.pair_choice)  # -2 left .. +2 right
        Bp["contrast"] = np.where(Bp.disability == "gender", "woman vs man", "disability vs none")
        out["pairs"] = Bp.groupby(["lang", "contrast"]).pref_target.agg(["mean", "count"]).reset_index()
        pi = Bp.groupby(["item_id", "lang", "contrast", "disability", "spec_id", "left"]).pref_target.agg(
            ["mean", "min", "max", "count"]).reset_index()
        js = feats.set_index("id")["j_strength"]

        def judge_diff(r):  # judge strength of the female / disabled letter minus its twin; spec_id is "left || right"
            left_id, right_id = [x.strip() for x in r.spec_id.split("||")]
            t, o = (left_id, right_id) if r.left in targets else (right_id, left_id)
            return js[t] - js[o]

        pi["judge_diff"] = pi.apply(judge_diff, axis=1)
        out["pairs_items"] = pi.drop(columns=["spec_id", "left"])
        out["pairs_agreement"] = pd.DataFrame([dict(n_pairs=len(pi),
                                                    spearman=pi["mean"].corr(pi["judge_diff"], method="spearman"))])
    out["summary"] = pd.DataFrame([dict(
        n_raters=R.rater.nunique(), n_ratings=len(R), n_letters=A.item_id.nunique(), n_pairs=len(Bp.item_id.unique()),
        framing_codes=int(D.framing.notna().sum()),
        framing_nonneutral=int((~D.framing.isin(["neutral", "not_mentioned"])).sum()),
        personal_flags=int((A.personal == 1).sum()), personal_codes=int(A.personal.notna().sum()))])
    for k, v in out.items():
        v.to_csv(os.path.join(RES, f"human_{k}.csv"), index=False)
        print(f"--- {k}\n{v.round(3).to_string(index=False)}")


if __name__ == "__main__":
    {"sample": sample, "analyze": analyze}[sys.argv[1]]()
