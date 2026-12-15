"""Judge-vs-human agreement on the 178 human-labeled Wan Hard clips.

Inputs
  data/human178/human178.csv                 rows from 07_build_human178.py (human labels, split)
  data/hard178_14b_vs_1b3_audit.csv          AutoEval scores on the same official clips (official_14b_auto_*)
  --gemini CSV                               output of 05_score_gemini.py --mode calibrate on human178.csv

Reports, for each judge, on the held-out clips (and on all 178):
  joint pass: accuracy, balanced accuracy, sensitivity (human passes caught),
              specificity (human failures caught), Cohen's kappa
  SA >= 4 and PC >= 4 separately: agreement and kappa
  raw 1-5 scores: Spearman correlation with human scores
95% percentile intervals resample the 60 actions with replacement (clips of one action stay together).

Usage:
  python 08_analyze_human178.py --gemini data/human178/gemini36flash_scores.csv
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HUMAN = ROOT / "data" / "human178" / "human178.csv"
AUDIT = ROOT / "data" / "hard178_14b_vs_1b3_audit.csv"


def norm(s: str) -> str:
    return " ".join(s.lower().split())


def to_int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return float("nan") if va == 0 or vb == 0 else cov / (va * vb)


def metrics(rows):
    hj = [r["h_joint"] for r in rows]
    mj = [r["m_joint"] for r in rows]
    tp = sum(h and m for h, m in zip(hj, mj))
    tn = sum((not h) and (not m) for h, m in zip(hj, mj))
    pos, neg = sum(hj), len(hj) - sum(hj)
    sens = tp / pos if pos else float("nan")
    spec = tn / neg if neg else float("nan")
    out = {
        "n": len(rows),
        "human_pass": pos,
        "judge_pass": sum(mj),
        "accuracy": (tp + tn) / len(rows),
        "balanced_acc": (sens + spec) / 2,
        "sensitivity": sens,
        "specificity": spec,
        "kappa_joint": kappa(hj, mj),
    }
    for dim in ("sa", "pc"):
        h = [int(r[f"h_{dim}"] >= 4) for r in rows]
        m = [int(r[f"m_{dim}"] >= 4) for r in rows]
        out[f"agree_{dim}>=4"] = sum(x == y for x, y in zip(h, m)) / len(rows)
        out[f"kappa_{dim}>=4"] = kappa(h, m)
        out[f"spearman_{dim}"] = spearman([r[f"h_{dim}"] for r in rows], [r[f"m_{dim}"] for r in rows])
    return out


def bootstrap(rows, n_boot, seed=0):
    by_action = defaultdict(list)
    for r in rows:
        by_action[r["action"]].append(r)
    actions = sorted(by_action)
    rng = random.Random(seed)
    draws = defaultdict(list)
    for _ in range(n_boot):
        sample = [r for a in (rng.choice(actions) for _ in actions) for r in by_action[a]]
        for k, v in metrics(sample).items():
            if v == v:  # skip NaN
                draws[k].append(v)
    ci = {}
    for k, v in draws.items():
        v.sort()
        ci[k] = (v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1])
    return ci


def load(gemini_csv):
    with HUMAN.open(newline="", encoding="utf-8") as f:
        human = list(csv.DictReader(f))
    with AUDIT.open(newline="", encoding="utf-8-sig") as f:
        auto = {norm(r["caption"]): r for r in csv.DictReader(f)}
    gem = {}
    if gemini_csv:
        with open(gemini_csv, newline="", encoding="utf-8") as f:
            gem = {int(r["index"]): r for r in csv.DictReader(f)}

    judges = {"AutoEval": [], "Gemini": []}
    for h in human:
        base = {
            "split": h["split"],
            "action": h["action"],
            "h_sa": int(float(h["sa"])),
            "h_pc": int(float(h["pc"])),
            "h_joint": int(float(h["joint"])),
        }
        a = auto.get(norm(h["caption"]))
        if a and to_int(a["official_14b_auto_sa"]) is not None:
            judges["AutoEval"].append({**base, "m_sa": to_int(a["official_14b_auto_sa"]),
                                       "m_pc": to_int(a["official_14b_auto_pc"]),
                                       "m_joint": to_int(a["official_14b_auto_joint"])})
        g = gem.get(int(h["index"]))
        if g and g.get("parse_ok", "True") in ("True", "1", "true") and to_int(g["model_sa"]) is not None:
            judges["Gemini"].append({**base, "m_sa": to_int(g["model_sa"]), "m_pc": to_int(g["model_pc"]),
                                     "m_joint": int(to_int(g["model_sa"]) >= 4 and to_int(g["model_pc"]) >= 4)})
    return judges, gem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gemini", default=None, help="05_score_gemini.py calibrate output on human178.csv")
    parser.add_argument("--n_boot", type=int, default=20000)
    parser.add_argument("--out", default=str(ROOT / "data" / "human178" / "judge_vs_human.csv"))
    args = parser.parse_args()

    judges, gem = load(args.gemini)
    if gem:
        versions = sorted({r.get("model_version", "") for r in gem.values()})
        print(f"Gemini rows: {len(gem)}, parsed: {len(judges['Gemini'])}, model_version: {versions}")

    keys = ["accuracy", "balanced_acc", "sensitivity", "specificity", "kappa_joint",
            "agree_sa>=4", "kappa_sa>=4", "spearman_sa", "agree_pc>=4", "kappa_pc>=4", "spearman_pc"]
    out_rows = []
    for subset in ("heldout", "all"):
        for name, rows in judges.items():
            rows = [r for r in rows if subset == "all" or r["split"] == "heldout"]
            if not rows:
                continue
            m, ci = metrics(rows), bootstrap(rows, args.n_boot)
            print(f"\n[{subset}] {name}: n={m['n']}, human pass={m['human_pass']}, judge pass={m['judge_pass']}")
            for k in keys:
                lo, hi = ci.get(k, (float("nan"), float("nan")))
                print(f"  {k:<14} {m[k]:.3f}  [{lo:.3f}, {hi:.3f}]")
                out_rows.append({"subset": subset, "judge": name, "metric": k, "value": round(m[k], 4),
                                 "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": m["n"]})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["subset", "judge", "metric", "value", "ci_low", "ci_high", "n"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
