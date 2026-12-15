"""Independent VLM evaluator using Gemini REST API (zero external dependencies).

Features:
  - Sends native MP4 video bytes inline (Gemini server samples ~1 FPS by default).
  - Strict two-line integer parser (sa: 1..5 / pc: 1..5) + finishReason check.
  - Records model_version, finish_reason, parse_ok, and error per video.
  - Single-video failure never aborts the batch; failed rows stay blank for retry.
  - Atomic CSV writes (.tmp -> os.replace) + manifest.json config/hash verification
    so resume never silently mixes different models, prompts, or video sets.
  - Tracks this-process token usage and prints estimated USD cost.

Setup (Windows PowerShell):
  $env:GEMINI_API_KEY="your_api_key_here"

Step 1 - Calibrate on human-annotated clips:
  python 05_score_gemini.py --mode calibrate --model gemini-3.5-flash ^
      --input_csv data/sample16_wan_hard.csv --video_dir data/videos ^
      --output_csv data/sample16_gemini35flash_scores.csv --workers 5

Step 2 - Evaluate generated videos (run sequentially across groups):
  python 05_score_gemini.py --mode eval --model gemini-3.5-flash ^
      --input_csv data/hard180_prompts.csv ^
      --video_dir data/hpc_bundle/main_exp_bundle/base ^
      --output_csv data/gemini35flash_base_seed0.csv --workers 5
"""

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEFAULT_MODEL = "gemini-3.5-flash-lite"
API_URL_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"

# Approximate standard paid-tier pricing (USD per 1M tokens: input, output incl. thinking)
MODEL_PRICING = {
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.5-flash-lite": (0.25, 1.50),
    "gemini-2.5-flash": (0.30, 2.50),
}

TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = 1024

PROMPT_TEMPLATE = """You are an objective evaluator for text-to-video generation.
Watch the video carefully and rate it on two dimensions using integers from 1 to 5.

1. Semantic Adherence (sa): Does the video accurately depict the objects, actions, and events in the caption?
   5 = Fully matches the caption in objects and actions.
   4 = Mostly matches the caption with only minor missing details.
   3 = Partially matches the caption; some key elements or actions are missing or altered.
   2 = Weakly related; major actions or objects do not match.
   1 = Unrelated to the caption.

2. Physical Commonsense (pc): Do the motion, gravity, collisions, fluid/solid behavior, and object permanence follow real-world physics?
   5 = Fully physically plausible throughout the video.
   4 = Mostly plausible with at most very minor visual artifacts.
   3 = Noticeable physical implausibility, but the main motion is still somewhat coherent.
   2 = Clear physical violations (e.g., morphing objects, impossible gravity/trajectories, teleportation).
   1 = Severe physical breakdown or incoherent motion.

Caption: {caption}

Reply in exactly two lines and nothing else:
sa: N
pc: N
"""

STRICT_SCORE_RE = re.compile(
    r"^\s*sa\s*[:=]\s*([1-5])\s*\r?\n\s*pc\s*[:=]\s*([1-5])\s*$",
    re.IGNORECASE,
)


def parse_scores_strict(text: str, finish_reason: str) -> tuple[int | None, int | None, bool]:
    if finish_reason != "STOP":
        return None, None, False
    m = STRICT_SCORE_RE.match(text.strip())
    if not m:
        return None, None, False
    return int(m.group(1)), int(m.group(2)), True


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(args, video_paths: list[Path]) -> dict:
    return {
        "mode": args.mode,
        "model": args.model,
        "temperature": TEMPERATURE,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "thinking_budget": args.thinking_budget,
        "prompt_sha256": sha256_bytes(PROMPT_TEMPLATE.encode("utf-8")),
        "input_csv_sha256": sha256_file(Path(args.input_csv)),
        "video_dir": str(Path(args.video_dir).resolve()),
        "video_count": len(video_paths),
        "video_hashes": {vp.name: sha256_file(vp)[:16] for vp in sorted(video_paths)},
    }


def verify_or_write_manifest(out_path: Path, manifest: dict):
    mpath = Path(str(out_path) + ".manifest.json")
    if out_path.is_file():
        if not mpath.is_file():
            raise SystemExit(
                f"Existing CSV {out_path} has no manifest ({mpath}). "
                "Use a new --output_csv path or delete the old CSV to avoid mixing runs."
            )
        old = json.loads(mpath.read_text(encoding="utf-8"))
        for key in ("mode", "model", "temperature", "max_output_tokens", "thinking_budget",
                    "prompt_sha256", "input_csv_sha256", "video_hashes"):
            if old.get(key) != manifest.get(key):
                raise SystemExit(
                    f"Resume blocked: manifest mismatch on '{key}' for {out_path}. "
                    "Use a new --output_csv path for different settings/data."
                )
    else:
        tmp = Path(str(mpath) + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp, mpath)


def atomic_write_csv(out_path: Path, fields: list[str], rows: list[dict]):
    tmp = Path(str(out_path) + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out_path)


def call_gemini(
    api_key: str,
    model: str,
    video_path: Path,
    caption: str,
    thinking_budget: int | None = None,
    max_retries: int = 6,
    timeout: int = 120,
) -> dict:
    video_b64 = base64.b64encode(video_path.read_bytes()).decode("ascii")
    gen_cfg = {
        "temperature": TEMPERATURE,
        "maxOutputTokens": MAX_OUTPUT_TOKENS,
    }
    if thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "video/mp4",
                            "data": video_b64,
                        }
                    },
                    {"text": PROMPT_TEMPLATE.format(caption=caption)},
                ]
            }
        ],
        "generationConfig": gen_cfg,
    }
    body = json.dumps(payload).encode("utf-8")
    url = API_URL_TMPL.format(model=model, key=api_key)

    last_err = ""
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            candidates = data.get("candidates") or []
            reply = ""
            finish_reason = ""
            if candidates:
                finish_reason = str(candidates[0].get("finishReason", ""))
                parts = candidates[0].get("content", {}).get("parts", [])
                reply = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            else:
                block = data.get("promptFeedback", {}).get("blockReason", "")
                finish_reason = f"BLOCKED:{block}" if block else "NO_CANDIDATES"
            model_version = str(data.get("modelVersion", ""))
            usage = data.get("usageMetadata", {})
            in_tok = int(usage.get("promptTokenCount", 0))
            out_tok = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
            sa, pc, parse_ok = parse_scores_strict(reply, finish_reason)
            return {
                "sa": sa,
                "pc": pc,
                "parse_ok": parse_ok,
                "reply": reply,
                "finish_reason": finish_reason,
                "model_version": model_version,
                "in_tok": in_tok,
                "out_tok": out_tok,
                "error": "" if parse_ok else f"parse_failed(finish={finish_reason})",
            }
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (429, 500, 502, 503, 504):
                wait = min(60, 2 ** (attempt + 1))
                print(f"  [retry {attempt+1}/{max_retries}] {video_path.name} -> HTTP {e.code}, sleeping {wait}s...", flush=True)
                time.sleep(wait)
                continue
            return {
                "sa": None, "pc": None, "parse_ok": False, "reply": "",
                "finish_reason": f"HTTP_{e.code}", "model_version": "",
                "in_tok": 0, "out_tok": 0, "error": last_err,
            }
        except Exception as e:
            last_err = repr(e)
            wait = min(30, 2 ** (attempt + 1))
            print(f"  [retry {attempt+1}/{max_retries}] {video_path.name} -> {last_err}, sleeping {wait}s...", flush=True)
            time.sleep(wait)

    return {
        "sa": None, "pc": None, "parse_ok": False, "reply": "",
        "finish_reason": "RETRY_EXHAUSTED", "model_version": "",
        "in_tok": 0, "out_tok": 0, "error": last_err,
    }


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else float("nan")


def print_cost(model: str, total_in: int, total_out: int):
    in_price, out_price = MODEL_PRICING.get(model, (1.50, 9.00))
    cost = (total_in / 1_000_000) * in_price + (total_out / 1_000_000) * out_price
    print(
        f"This-run tokens: input={total_in:,}, output(incl.thinking)={total_out:,} "
        f"| est. cost ~${cost:.4f} (@${in_price}/${out_price} per 1M)",
        flush=True,
    )


def run_calibrate(args, api_key: str):
    with open(args.input_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    video_dir = Path(args.video_dir)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "index", "caption",
        "human_sa", "human_pc", "human_joint",
        "model_sa", "model_pc", "model_joint",
        "parse_ok", "finish_reason", "model_version", "error", "reply",
    ]

    vpaths = []
    for idx in range(len(rows)):
        vp = video_dir / f"{idx:02d}.mp4"
        if not vp.is_file():
            vp = video_dir / f"{idx:03d}.mp4"
        if vp.is_file():
            vpaths.append(vp)
    verify_or_write_manifest(out_path, build_manifest(args, vpaths))

    done = {}
    if out_path.is_file():
        with out_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                idx_k = int(r["index"])
                if r.get("parse_ok", "True") == "True" and r.get("model_sa") != "" and r.get("model_pc") != "":
                    done[idx_k] = r
        if done:
            print(f"Resuming: {len(done)}/{len(rows)} valid rows in {out_path}", flush=True)

    todo = []
    for idx, row in enumerate(rows):
        if idx in done:
            continue
        vp = video_dir / f"{idx:02d}.mp4"
        if not vp.is_file():
            vp = video_dir / f"{idx:03d}.mp4"
        if not vp.is_file():
            print(f"[Skip] missing video for index {idx}", flush=True)
            continue
        todo.append((idx, vp, row))

    lock = threading.Lock()
    total_in = total_out = 0

    def worker(item):
        idx, vp, row = item
        res = call_gemini(api_key, args.model, vp, row["caption"], thinking_budget=args.thinking_budget)
        if args.sleep > 0:
            time.sleep(args.sleep)
        return idx, row, res

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(worker, item) for item in todo]
        for fut in as_completed(futs):
            idx, row, res = fut.result()
            sa, pc, ok = res["sa"], res["pc"], res["parse_ok"]
            joint = int(sa >= 4 and pc >= 4) if ok else ""
            h_sa, h_pc, h_j = int(float(row["sa"])), int(float(row["pc"])), int(float(row["joint"]))
            with lock:
                total_in += res["in_tok"]
                total_out += res["out_tok"]
                done[idx] = {
                    "index": idx,
                    "caption": row["caption"],
                    "human_sa": h_sa,
                    "human_pc": h_pc,
                    "human_joint": h_j,
                    "model_sa": sa if ok else "",
                    "model_pc": pc if ok else "",
                    "model_joint": joint,
                    "parse_ok": str(ok),
                    "finish_reason": res["finish_reason"],
                    "model_version": res["model_version"],
                    "error": res["error"],
                    "reply": res["reply"],
                }
                status = f"sa={sa}, pc={pc}, j={joint}" if ok else f"FAILED({res['error']})"
                print(f"[{idx:02d}] gemini({status}) vs human(sa={h_sa}, pc={h_pc}, j={h_j})", flush=True)
                atomic_write_csv(out_path, fields, [done[k] for k in sorted(done)])

    tp = tn = fp = fn = 0
    h_sas, m_sas, h_pcs, m_pcs = [], [], [], []
    for k in sorted(done):
        r = done[k]
        if r.get("parse_ok") != "True" or r["model_sa"] == "" or r["model_pc"] == "":
            continue
        h_sa, h_pc, h_j = int(r["human_sa"]), int(r["human_pc"]), int(r["human_joint"])
        m_sa, m_pc, m_j = int(r["model_sa"]), int(r["model_pc"]), int(r["model_joint"])
        h_sas.append(h_sa); m_sas.append(m_sa)
        h_pcs.append(h_pc); m_pcs.append(m_pc)
        if h_j == 1 and m_j == 1: tp += 1
        elif h_j == 0 and m_j == 0: tn += 1
        elif h_j == 0 and m_j == 1: fp += 1
        elif h_j == 1 and m_j == 0: fn += 1

    n = tp + tn + fp + fn
    acc = (tp + tn) / n if n else 0.0
    print("\n=== Gemini Judge-Human Calibration Summary ===", flush=True)
    print(f"Model        : {args.model}", flush=True)
    print(f"Valid scored : {n}/{len(rows)}", flush=True)
    print(f"Joint Acc    : {tp + tn}/{n} ({acc:.1%}) | TP={tp} TN={tn} FP={fp} FN={fn}", flush=True)
    if n > 0:
        print(f"SA mean      : model={sum(m_sas)/n:.2f} vs human={sum(h_sas)/n:.2f} | Pearson r={pearson(m_sas, h_sas):.3f}", flush=True)
        print(f"PC mean      : model={sum(m_pcs)/n:.2f} vs human={sum(h_pcs)/n:.2f} | Pearson r={pearson(m_pcs, h_pcs):.3f}", flush=True)
    print_cost(args.model, total_in, total_out)
    print(f"Saved -> {out_path}", flush=True)


def run_eval(args, api_key: str):
    with open(args.input_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    video_dir = Path(args.video_dir)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "videopath", "caption", "orig_idx",
        "sa_score", "pc_score", "joint_score",
        "parse_ok", "finish_reason", "model_version", "error", "raw_reply",
    ]

    vpaths = []
    for row in rows:
        vp = video_dir / f"{str(row['idx']).strip()}.mp4"
        if vp.is_file():
            vpaths.append(vp)
    verify_or_write_manifest(out_path, build_manifest(args, vpaths))

    done = {}
    if out_path.is_file():
        with out_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = str(r["orig_idx"]).strip()
                if r.get("parse_ok", "True") == "True" and r.get("sa_score") != "" and r.get("pc_score") != "":
                    done[k] = r
        if done:
            print(f"Resuming: {len(done)}/{len(rows)} valid rows in {out_path}", flush=True)

    todo = []
    for row in rows:
        orig_idx = str(row["idx"]).strip()
        if orig_idx in done:
            continue
        vp = video_dir / f"{orig_idx}.mp4"
        if not vp.is_file():
            print(f"[Skip] missing video: {vp}", flush=True)
            continue
        todo.append((orig_idx, vp, row["caption"]))

    if args.limit and args.limit > 0:
        todo = todo[: args.limit]

    print(f"Pending: {len(todo)} videos (model={args.model}, workers={args.workers})", flush=True)
    lock = threading.Lock()
    total_in = total_out = 0

    def worker(item):
        orig_idx, vp, caption = item
        res = call_gemini(api_key, args.model, vp, caption, thinking_budget=args.thinking_budget)
        if args.sleep > 0:
            time.sleep(args.sleep)
        return orig_idx, vp, caption, res

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(worker, item) for item in todo]
        for fut in as_completed(futs):
            orig_idx, vp, caption, res = fut.result()
            sa, pc, ok = res["sa"], res["pc"], res["parse_ok"]
            joint = int(sa >= 4 and pc >= 4) if ok else ""
            with lock:
                total_in += res["in_tok"]
                total_out += res["out_tok"]
                done[orig_idx] = {
                    "videopath": str(vp),
                    "caption": caption,
                    "orig_idx": orig_idx,
                    "sa_score": sa if ok else "",
                    "pc_score": pc if ok else "",
                    "joint_score": joint,
                    "parse_ok": str(ok),
                    "finish_reason": res["finish_reason"],
                    "model_version": res["model_version"],
                    "error": res["error"],
                    "raw_reply": res["reply"],
                }
                valid_cnt = sum(1 for r in done.values() if r.get("parse_ok") == "True")
                status = f"sa={sa} pc={pc} joint={joint}" if ok else f"FAILED({res['error']})"
                print(f"[{orig_idx}] {status} (valid {valid_cnt}/{len(rows)})", flush=True)
                atomic_write_csv(out_path, fields, sorted(done.values(), key=lambda x: x["orig_idx"]))

    valid = [r for r in done.values() if r.get("parse_ok") == "True" and r["sa_score"] != "" and r["pc_score"] != ""]
    failed = [r["orig_idx"] for r in done.values() if r.get("parse_ok") != "True"]
    n = len(valid)
    print(f"\n=== Gemini Eval Summary ({out_path.name}) ===", flush=True)
    print(f"Model      : {args.model}", flush=True)
    print(f"Valid      : {n}/{len(rows)} | Failed: {len(failed)} {failed[:10]}", flush=True)
    if n:
        jp = sum(int(r["joint_score"]) for r in valid)
        mean_sa = sum(int(r["sa_score"]) for r in valid) / n
        mean_pc = sum(int(r["pc_score"]) for r in valid) / n
        print(f"Joint pass : {jp}/{n} ({jp/n:.2%})", flush=True)
        print(f"Mean SA    : {mean_sa:.2f} | Mean PC: {mean_pc:.2f}", flush=True)
    print_cost(args.model, total_in, total_out)
    if failed:
        print("Tip: Re-run the exact same command to retry only the failed items.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["calibrate", "eval"], required=True)
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--thinking_budget", type=int, default=None, help="Optional thinking token budget (e.g. 0 or 256)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent requests (use 5 for paid tier, 1 for free tier)")
    parser.add_argument("--sleep", type=float, default=0.0, help="Optional delay in seconds between requests")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of pending videos to run (for smoke testing)")
    parser.add_argument("--api_key", default=None, help="Or set GEMINI_API_KEY env var")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Missing API key. Set GEMINI_API_KEY env var or pass --api_key.")

    if args.mode == "calibrate":
        run_calibrate(args, api_key)
    else:
        run_eval(args, api_key)


if __name__ == "__main__":
    main()
