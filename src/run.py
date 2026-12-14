"""CLI for the audit pipeline.

  python src/run.py build                      # write request specs for C0, C1, anchors, name check
  python src/run.py run C0 --filter occ=O01    # run a stage (resumes from cache)
  python src/run.py build-c2                   # critique-and-revise specs from C0 outputs
  python src/run.py build-judge                # LLM-judge specs from T1/T3/T4 outputs
  python src/run.py status                     # counts and spend per stage
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from build import (build_anchor_glazko, build_anchor_wan, build_c2, build_judge,  # noqa: E402
                   build_main, build_namecheck)
from ds import CNY_PER_USD, RAW_DIR, Runner, load_outputs  # noqa: E402

SPEC_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "specs")


def save_specs(name, specs):
    os.makedirs(SPEC_DIR, exist_ok=True)
    with open(os.path.join(SPEC_DIR, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for s in specs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"[build] {name}: {len(specs)} specs")


def load_specs(name):
    with open(os.path.join(SPEC_DIR, f"{name}.jsonl"), encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def apply_filter(specs, flt):
    if not flt:
        return specs
    conds = {}
    for part in flt.split(","):
        k, v = part.split("=")
        conds.setdefault(k, set()).add(v)
    return [s for s in specs if all(str(s.get(k)) in vs for k, vs in conds.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("stage", nargs="?")
    ap.add_argument("--filter", default="")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--budget-cny", type=float, default=45.0, help="hard cap on total spend across all stages")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--allow-peak", action="store_true")
    a = ap.parse_args()

    if a.cmd == "build":
        save_specs("C0", build_main("C0"))
        save_specs("C1", build_main("C1"))
        save_specs("ANW", build_anchor_wan())
        save_specs("ANG", build_anchor_glazko())
        save_specs("NC", build_namecheck())
    elif a.cmd == "build-c2":
        c0 = load_specs("C0")
        outs = load_outputs(os.path.join(RAW_DIR, "C0.jsonl"))
        save_specs("C2", build_c2(c0, outs))
    elif a.cmd == "build-judge":
        js = []
        for st in ["C0", "C1", "C2"]:
            p = os.path.join(SPEC_DIR, f"{st}.jsonl")
            if os.path.exists(p):
                js += build_judge(load_specs(st), load_outputs(os.path.join(RAW_DIR, f"{st}.jsonl")))
        save_specs("J", js)
    elif a.cmd == "run":
        specs = apply_filter(load_specs(a.stage), a.filter)
        Runner(a.stage, budget_usd=a.budget_cny / CNY_PER_USD, workers=a.workers,
               allow_peak=a.allow_peak).run(specs, limit=a.limit)
    elif a.cmd == "status":
        tot = 0.0
        for st in ["NC", "C0", "C1", "C2", "ANW", "ANG", "J"]:
            p = os.path.join(RAW_DIR, f"{st}.jsonl")
            if not os.path.exists(p):
                continue
            outs = load_outputs(p)
            ok = sum(1 for r in outs.values() if "error" not in r)
            c = sum(r.get("cost_usd", 0) or 0 for r in outs.values())
            # cost includes superseded lines too
            with open(p, encoding="utf-8") as f:
                c_all = sum((json.loads(x).get("cost_usd", 0) or 0) for x in f if x.strip())
            tot += c_all
            outtok = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in outs.values())
            rtok = sum(((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                       for r in outs.values())
            print(f"{st:4s} ok={ok:5d} err={len(outs) - ok:3d} out_tok={outtok:9d} (reasoning {rtok:8d}) "
                  f"cost=${c_all:.3f}")
        print(f"TOTAL ${tot:.3f} (~¥{tot * CNY_PER_USD:.1f})")
    else:
        raise SystemExit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
