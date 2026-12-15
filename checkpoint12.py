"""Package the existing HPC checkpoint screen, then score and plot it locally."""
import argparse
import csv
import io
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
STEPS = (0, 1000, 2000, 3000)
IDS = "006 022 026 028 035 057 062 070 139 151 163 173".split()


def selected(path, key):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r[key].strip().zfill(3) in IDS]
    result = {r[key].strip().zfill(3): r for r in rows}
    if len(rows) != len(IDS) or set(result) != set(IDS):
        raise ValueError(f"Expected one row for each of the 12 prompt IDs in {path}")
    return result


def write_csv(archive, name, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    archive.writestr("checkpoint12/" + name, stream.getvalue())


def pack(directory, score_1000=None):
    directory = directory.resolve()
    prompts = selected(directory / "hard180_prompts.csv", "idx")
    files = {0: "score_base/slice1.csv", 3000: "score_lora/slice1.csv",
             1000: score_1000 or "checkpoint_screen/score_step1000/slice1.csv",
             2000: "checkpoint_screen/score_step2000/slice1.csv"}
    output = directory / "checkpoint12.zip"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / output.name
        with zipfile.ZipFile(staged, "w") as archive:
            write_csv(archive, "prompts.csv", [dict(idx=i, caption=prompts[i]["caption"]) for i in IDS])
            for step, filename in files.items():
                scores = selected(directory / filename, "orig_idx")
                for idx, row in scores.items():
                    if row["caption"].strip() != prompts[idx]["caption"].strip():
                        raise ValueError(f"Caption mismatch at step {step}, ID {idx}")
                    if step:
                        video = directory / row["videopath"]
                        if video.stem != idx or video.stat().st_size < 1000:
                            raise ValueError(f"Check video for step {step}, ID {idx}: {video}")
                        archive.write(video, f"checkpoint12/step{step}/{idx}.mp4")
                write_csv(archive, f"auto_{step}.csv", [scores[i] for i in IDS])
        os.replace(staged, output)
    print(f"{output} (36 checkpoint videos, 4 AutoEval score tables, 12 prompts)")


def run():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = ROOT / "data/checkpoint12"
    prompts = selected(folder / "prompts.csv", "idx")
    base = ROOT / "data/gemini35flash_scores/base_seed0.csv"
    summary = []
    versions = set()
    for step in STEPS:
        gemini = folder / f"gemini_{step}.csv" if step else base
        if step:
            subprocess.run([sys.executable, str(ROOT / "05_score_gemini.py"), "--mode", "eval",
                            "--model", "gemini-3.5-flash", "--workers", "5",
                            "--input_csv", str(folder / "prompts.csv"), "--video_dir",
                            str(folder / f"step{step}"), "--output_csv", str(gemini)], check=True)
        for judge, path in [("AutoEval", folder / f"auto_{step}.csv"), ("Gemini", gemini)]:
            rows = selected(path, "orig_idx")
            for idx, row in rows.items():
                if row["caption"].strip() != prompts[idx]["caption"].strip():
                    raise ValueError(f"Caption mismatch: {path}, ID {idx}")
                if judge == "Gemini":
                    if row["parse_ok"] != "True":
                        raise ValueError(f"Incomplete Gemini score: {path}, ID {idx}. Rerun to retry.")
                    versions.add(row["model_version"])
            passed = sum(int(r["joint_score"]) for r in rows.values())
            summary.append(dict(step=step, judge=judge, n=len(rows), passed=passed,
                                SA=mean(int(r["sa_score"]) for r in rows.values()),
                                PC=mean(int(r["pc_score"]) for r in rows.values()),
                                joint_percent=100 * passed / len(rows)))
    print("Gemini response model versions:", sorted(versions))
    if len(versions) != 1 or "" in versions:
        print("Version mismatch or unknown version: report this when interpreting the curves.")
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    for ax, (metric, label) in zip(axes, [("SA", "Mean semantic score"), ("PC", "Mean physics score"),
                                         ("joint_percent", "Joint pass rate (%)")]):
        for judge in ("AutoEval", "Gemini"):
            values = [r[metric] for r in summary if r["judge"] == judge]
            ax.plot(STEPS, values, marker="o", label=judge)
        ax.set(xticks=STEPS, xticklabels=["Base", "1k", "2k", "3k"], ylabel=label,
               ylim=(0, 100) if metric == "joint_percent" else (1, 5))
        ax.grid(axis="y", alpha=.25)
    axes[0].legend()
    fig.suptitle("Self-trained PhyGDPO checkpoints | 12 paired hard prompts | seed 0")
    fig.savefig(folder / "checkpoint_curves.png", dpi=200)
    plt.close(fig)
    print(folder / "summary.csv", folder / "checkpoint_curves.png", sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack_parser = commands.add_parser("pack")
    pack_parser.add_argument("eval_hard_dir", type=Path)
    pack_parser.add_argument("--score-1000", type=Path, help="Optional seed-0 PhyGDPO 1k score CSV")
    commands.add_parser("run")
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.eval_hard_dir, args.score_1000)
    else:
        run()
