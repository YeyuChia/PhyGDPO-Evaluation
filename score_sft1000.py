"""Score seed-0 SFT videos with the existing Gemini protocol and compare matched prompts."""
import csv
import getpass
import importlib
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

judge = importlib.import_module("05_score_gemini")
data = Path(__file__).resolve().parent / "data"
sft = data / "sft1000_180"
folder = data / "gemini_checkpoint_scores"
output = folder / "sft1000_seed0.csv"
model = "gemini-3.6-flash"
args = SimpleNamespace(mode="eval", model=model, workers=5, sleep=0, limit=0,
                       thinking_budget=None, input_csv=data / "hard180_prompts.csv",
                       video_dir=sft / "sft1000_seed0", output_csv=output)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise SystemExit(message)


prompts = {r["idx"]: r["caption"].strip() for r in read(args.input_csv)}


def scores(path, partial=False):
    result = {}
    for r in read(path):
        i = r["orig_idx"]
        require(i not in result and prompts.get(i) == r["caption"].strip(),
                f"Caption or ID mismatch: {path} {i}")
        if partial and r.get("parse_ok") != "True":
            continue
        require(r.get("parse_ok", "True") == "True" and r.get("model_version", model) == model,
                f"Check response for {path} {i}")
        sa, pc, joint = (int(r[k + "_score"]) for k in ("sa", "pc", "joint"))
        require(1 <= sa <= 5 and 1 <= pc <= 5 and joint == (min(sa, pc) >= 4),
                f"Invalid score for {i}")
        result[i] = sa, pc, joint
    require(partial or result.keys() == prompts.keys(), f"Incomplete: {path}")
    return result


def compare(name, groups):
    lines = []
    for label, group in groups.items():
        n = len(group)
        sa, pc, passed = (sum(x) for x in zip(*group.values()))
        print(f"{name} {label}: {passed}/{n} ({passed/n:.2%}), SA={sa/n:.3f}, PC={pc/n:.3f}")
        if label == "SFT1000":
            continue
        delta = [groups["SFT1000"][i][2] - group[i][2] for i in prompts]
        wins, losses = delta.count(1), delta.count(-1)
        m = wins + losses
        p = min(1, 2 * sum(math.comb(m,j) for j in range(min(wins,losses)+1)) / 2**m)
        print(f"  SFT minus {label}: {100*sum(delta)/n:+.2f} pp, gains={wins}, losses={losses}, exact McNemar p={p:.4f}")
        lines.append(dict(judge=name, reference=label, n=n, reference_pass=passed,
                          sft_pass=passed+sum(delta), delta_pp=100*sum(delta)/n,
                          gains=wins, losses=losses, mcnemar_p=p))
    return lines


def main():
    require(len(prompts) == len(read(args.input_csv)) == 180 and
            read(args.input_csv) == read(sft / "hard180_prompts.csv"), "Check prompt files")
    paths = sorted(args.video_dir.glob("*.mp4"))
    require({p.stem for p in paths} == set(prompts) and all(p.stat().st_size > 1000 for p in paths),
            "Expected 180 complete SFT clips")
    manifest = judge.build_manifest(args, paths)
    prior = json.loads((folder / "step1000_seed0.csv.manifest.json").read_text(encoding="utf-8"))
    for k in ("model","mode","temperature","max_output_tokens","thinking_budget","input_csv_sha256","prompt_sha256"):
        require(manifest[k] == prior[k], f"Scoring protocol changed: {k}")
    require(len(set(manifest["video_hashes"].values())) == 180, "Duplicate SFT videos")
    require(manifest["video_hashes"] != prior["video_hashes"], "Identical to PhyGDPO videos")
    auto = data / "checkpoint_autoeval_scores"
    lines = compare("AutoEval", {
        "Base": scores(auto / "score_base/slice1.csv"),
        "PhyGDPO1000": scores(auto / "score_dpo1000_seed0/slice1.csv"),
        "SFT1000": scores(sft / "score_sft1000_seed0/slice1.csv")})
    gem = {"Base": scores(data / "gemini35flash_scores/base_seed0.csv"),
           "PhyGDPO1000": scores(folder / "step1000_seed0.csv")}
    if output.exists():
        judge.verify_or_write_manifest(output, manifest)
    done = len(scores(output, partial=True)) if output.exists() else 0
    print(f"Gemini SFT: {done}/180 complete. Video and protocol checks passed.")
    if "--check" in sys.argv:
        return
    if done < 180:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key and sys.stdin.isatty():
            key = getpass.getpass("Gemini API key (hidden, not saved): ").strip()
        require(key, "Run in an interactive PowerShell terminal or set GEMINI_API_KEY.")
        if not done:
            args.limit = 1
            judge.run_eval(args, key)
            require(len(scores(output, partial=True)) == 1, "First request failed. Check API access, then rerun.")
        args.limit = 0
        judge.run_eval(args, key)
    require(len(scores(output, partial=True)) == 180, "Rerun to retry missing or failed requests.")
    gem["SFT1000"] = scores(output)
    lines.extend(compare("Gemini", gem))
    dest = sft / "comparison_seed0.csv"
    with dest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    print("Saved", dest)


if __name__ == "__main__":
    main()
