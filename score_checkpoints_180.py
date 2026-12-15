"""Score the three self-trained Hard-180 checkpoints using the main Gemini rubric."""
import csv
import getpass
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BUNDLE = DATA / "phygdpo_checkpoints_180"
OUTPUT = DATA / "gemini_checkpoint_scores"
SCORER = ROOT / "05_score_gemini.py"
MODEL = "gemini-3.6-flash"
STEPS = (1000, 2000, 3000)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def preflight():
    prompts = BUNDLE / "hard180_prompts.csv"
    config = json.loads((DATA / "gemini35flash_scores/base_seed0.csv.manifest.json").read_text())
    scorer = runpy.run_path(str(SCORER))
    if (hashlib.sha256(prompts.read_bytes()).hexdigest() != config["input_csv_sha256"]
            or scorer["sha256_bytes"](scorer["PROMPT_TEMPLATE"].encode()) != config["prompt_sha256"]
            or scorer["TEMPERATURE"] != config["temperature"]
            or scorer["MAX_OUTPUT_TOKENS"] != config["max_output_tokens"]
            or config["thinking_budget"] is not None):
        raise SystemExit("Prompt list or scoring configuration differs from the main experiment.")
    rows = read_rows(prompts)
    ids = {row["idx"] for row in rows}
    if len(ids) != 180 or len(rows) != 180:
        raise SystemExit("Expected 180 unique prompts.")
    for step in STEPS:
        for idx in ids:
            path = BUNDLE / f"step{step}" / f"{idx}.mp4"
            with path.open("rb") as stream:
                if path.stat().st_size <= 1000 or stream.read(8)[4:] != b"ftyp":
                    raise SystemExit(f"Check MP4: {path}")
        print(f"Step {step}: 180/180 MP4 files found", flush=True)
    return ids


def scores(path, ids):
    if not path.exists():
        return []
    rows = read_rows(path)
    keys = {r["orig_idx"] for r in rows}
    if len(keys) != len(rows) or not keys.issubset(ids):
        raise SystemExit(f"Duplicate or unexpected IDs in {path}")
    valid = [r for r in rows if r["parse_ok"] == "True"]
    if any(r["model_version"] != MODEL for r in valid):
        raise SystemExit(f"Unexpected Gemini version in {path}. Check model_version.")
    return valid


def main():
    ids = preflight()
    if sys.argv[1:] == ["--check"]:
        return
    if sys.argv[1:]:
        raise SystemExit("Usage: score_checkpoints_180.py [--check]")
    env = os.environ.copy()
    for step in STEPS:
        path = OUTPUT / f"step{step}_seed0.csv"
        command = [sys.executable, str(SCORER), "--mode", "eval", "--model", MODEL,
                   "--input_csv", str(BUNDLE / "hard180_prompts.csv"),
                   "--video_dir", str(BUNDLE / f"step{step}"),
                   "--output_csv", str(path), "--workers", "5"]
        valid = scores(path, ids)
        if len(valid) < 180 and not env.get("GEMINI_API_KEY"):
            env["GEMINI_API_KEY"] = getpass.getpass("Gemini API key (hidden): ").strip()
            if not env["GEMINI_API_KEY"]:
                raise SystemExit("Missing API key.")
        if not valid:
            subprocess.run(command + ["--limit", "1"], env=env, check=True)
            valid = scores(path, ids)
            if not valid:
                raise SystemExit(f"First request failed. Check {path} before retrying.")
        if len(valid) < 180:
            subprocess.run(command, env=env, check=True)
            valid = scores(path, ids)
        if len(valid) != 180:
            raise SystemExit(f"Step {step}: {len(valid)}/180 valid. Rerun to resume.")
        passed = sum(int(r["joint_score"]) for r in valid)
        print(f"Step {step}: 180 valid, {passed}/180 passed ({passed/180:.2%})", flush=True)


if __name__ == "__main__":
    main()
