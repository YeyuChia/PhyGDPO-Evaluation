"""Independent VLM evaluator using OpenRouter Chat Completions API (native MP4 video).

Zero external dependencies (Python standard library only).
Features:
  - Sends native MP4 video bytes as data:video/mp4;base64 via OpenRouter.
  - Deterministic decoding (temperature=0.0, max_tokens=1024 so reasoning is never truncated).
  - Automatic retry with backoff on HTTP 429/5xx.
  - Concurrent requests (--workers) + incremental save + automatic resume in BOTH modes.
  - Prints exact token usage and USD cost reported by OpenRouter.

Setup (Windows PowerShell):
  $env:OPENROUTER_API_KEY="sk-or-v1-..."

Step 1 - Calibrate on 16 (or 60) official human-annotated VideoPhy-2 clips (~10s):
  python 06_score_openrouter.py --mode calibrate ^
      --input_csv data/sample16_wan_hard.csv ^
      --video_dir data/videos ^
      --output_csv data/sample16_openrouter_scores.csv ^
      --workers 4

Step 2 - Evaluate generated videos (~1 min per 180 videos with --workers 6):
  python 06_score_openrouter.py --mode eval ^
      --input_csv data/hard180_prompts.csv ^
      --video_dir data/eval_videos/base ^
      --output_csv data/openrouter_base_seed0.csv ^
      --workers 6
"""

import argparse
import base64
import csv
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

DEFAULT_MODEL = "google/gemini-2.5-flash"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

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


def parse_scores(text: str) -> tuple[int | None, int | None]:
    sa = re.search(r"sa\s*[:=]\s*([1-5])", text, re.I)
    pc = re.search(r"pc\s*[:=]\s*([1-5])", text, re.I)
    return (int(sa.group(1)) if sa else None, int(pc.group(1)) if pc else None)


def call_openrouter(
    api_key: str,
    model: str,
    video_path: Path,
    caption: str,
    max_retries: int = 6,
    timeout: int = 120,
) -> tuple[int | None, int | None, str, int, int, float]:
    video_b64 = base64.b64encode(video_path.read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {
                            "url": f"data:video/mp4;base64,{video_b64}",
                        },
                    },
                    {
                        "type": "text",
                        "text": PROMPT_TEMPLATE.format(caption=caption),
                    },
                ],
            }
        ],
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "NYU-PhyGDPO-Eval",
    }

    last_err = None
    for attempt in range(max_retries):
        req = urllib.request.Request(API_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            reply = ""
            if choices:
                msg = choices[0].get("message", {})
                content = msg.get("content", "")
                if isinstance(content, list):
                    reply = "".join(p.get("text", "") for p in content if isinstance(p, dict)).strip()
                else:
                    reply = str(content or "").strip()
            usage = data.get("usage", {})
            in_tok = int(usage.get("prompt_tokens", 0))
            out_tok = int(usage.get("completion_tokens", 0))
            cost = float(usage.get("cost", 0.0) or 0.0)
            sa, pc = parse_scores(reply)
            return sa, pc, reply, in_tok, out_tok, cost
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:350]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (429, 500, 502, 503, 504):
                wait = min(60, 2 ** (attempt + 1))
                print(f"  [retry {attempt+1}/{max_retries}] {video_path.name} -> HTTP {e.code}, sleeping {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(last_err) from e
        except Exception as e:
            last_err = repr(e)
            wait = min(30, 2 ** (attempt + 1))
            print(f"  [retry {attempt+1}/{max_retries}] {video_path.name} -> {last_err}, sleeping {wait}s...", flush=True)
            time.sleep(wait)

    raise RuntimeError(f"Failed after {max_retries} retries for {video_path.name}: {last_err}")


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else float("nan")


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
        "reply",
    ]

    done = {}
    if out_path.is_file():
        with out_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("model_sa") != "" and r.get("model_pc") != "":
                    done[int(r["index"])] = r
        if done:
            print(f"Resuming: {len(done)}/{len(rows)} already scored in {out_path}", flush=True)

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
    total_cost = 0.0

    def save_locked():
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(done[k] for k in sorted(done))

    def worker(item):
        idx, vp, row = item
        sa, pc, reply, in_tok, out_tok, cost = call_openrouter(api_key, args.model, vp, row["caption"])
        return idx, row, sa, pc, reply, in_tok, out_tok, cost

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(worker, item) for item in todo]
        for fut in as_completed(futs):
            idx, row, sa, pc, reply, in_tok, out_tok, cost = fut.result()
            joint = int(sa is not None and pc is not None and sa >= 4 and pc >= 4)
            h_sa, h_pc, h_j = int(float(row["sa"])), int(float(row["pc"])), int(float(row["joint"]))
            with lock:
                total_in += in_tok
                total_out += out_tok
                total_cost += cost
                done[idx] = {
                    "index": idx,
                    "caption": row["caption"],
                    "human_sa": h_sa,
                    "human_pc": h_pc,
                    "human_joint": h_j,
                    "model_sa": sa if sa is not None else "",
                    "model_pc": pc if pc is not None else "",
                    "model_joint": joint if (sa is not None and pc is not None) else "",
                    "reply": reply,
                }
                print(f"[{idx:02d}] model(sa={sa}, pc={pc}, j={joint}) vs human(sa={h_sa}, pc={h_pc}, j={h_j})", flush=True)
                save_locked()

    tp = tn = fp = fn = 0
    h_sas, m_sas, h_pcs, m_pcs = [], [], [], []
    for k in sorted(done):
        r = done[k]
        if r["model_sa"] == "" or r["model_pc"] == "":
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
    print("\n=== OpenRouter Judge-Human Calibration Summary ===", flush=True)
    print(f"Model        : {args.model}", flush=True)
    print(f"Valid scored : {n}/{len(rows)}", flush=True)
    print(f"Joint Acc    : {tp + tn}/{n} ({acc:.1%}) | TP={tp} TN={tn} FP={fp} FN={fn}", flush=True)
    if n > 0:
        print(f"SA mean      : model={sum(m_sas)/n:.2f} vs human={sum(h_sas)/n:.2f} | Pearson r={pearson(m_sas, h_sas):.3f}", flush=True)
        print(f"PC mean      : model={sum(m_pcs)/n:.2f} vs human={sum(h_pcs)/n:.2f} | Pearson r={pearson(m_pcs, h_pcs):.3f}", flush=True)
    print(f"Tokens used  : input={total_in:,}, output={total_out:,} | cost=${total_cost:.4f}", flush=True)
    print(f"Saved -> {out_path}", flush=True)


def run_eval(args, api_key: str):
    with open(args.input_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    video_dir = Path(args.video_dir)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fields = ["videopath", "caption", "orig_idx", "sa_score", "pc_score", "joint_score", "raw_reply"]

    done = {}
    if out_path.is_file():
        with out_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("sa_score") != "" and r.get("pc_score") != "":
                    done[str(r["orig_idx"]).strip()] = r
        if done:
            print(f"Resuming: {len(done)}/{len(rows)} already scored in {out_path}", flush=True)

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

    print(f"Pending: {len(todo)} videos (model={args.model}, workers={args.workers})", flush=True)
    lock = threading.Lock()
    total_in = total_out = 0
    total_cost = 0.0

    def save_locked():
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(sorted(done.values(), key=lambda x: x["orig_idx"]))

    def worker(item):
        orig_idx, vp, caption = item
        sa, pc, reply, in_tok, out_tok, cost = call_openrouter(api_key, args.model, vp, caption)
        return orig_idx, vp, caption, sa, pc, reply, in_tok, out_tok, cost

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(worker, item) for item in todo]
        for fut in as_completed(futs):
            orig_idx, vp, caption, sa, pc, reply, in_tok, out_tok, cost = fut.result()
            joint = int(sa is not None and pc is not None and sa >= 4 and pc >= 4)
            with lock:
                total_in += in_tok
                total_out += out_tok
                total_cost += cost
                done[orig_idx] = {
                    "videopath": str(vp),
                    "caption": caption,
                    "orig_idx": orig_idx,
                    "sa_score": sa if sa is not None else "",
                    "pc_score": pc if pc is not None else "",
                    "joint_score": joint if (sa is not None and pc is not None) else "",
                    "raw_reply": reply,
                }
                print(f"[{orig_idx}] sa={sa} pc={pc} joint={joint} ({len(done)}/{len(rows)})", flush=True)
                save_locked()

    valid = [r for r in done.values() if r["sa_score"] != "" and r["pc_score"] != ""]
    n = len(valid)
    if n:
        jp = sum(int(r["joint_score"]) for r in valid)
        mean_sa = sum(int(r["sa_score"]) for r in valid) / n
        mean_pc = sum(int(r["pc_score"]) for r in valid) / n
        print(f"\n=== OpenRouter Eval Summary ({out_path.name}) ===", flush=True)
        print(f"Model      : {args.model}", flush=True)
        print(f"Joint pass : {jp}/{n} ({jp/n:.2%})", flush=True)
        print(f"Mean SA    : {mean_sa:.2f} | Mean PC: {mean_pc:.2f}", flush=True)
        print(f"Tokens     : input={total_in:,}, output={total_out:,} | cost=${total_cost:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["calibrate", "eval"], required=True)
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--api_key", default=None, help="Or set OPENROUTER_API_KEY env var")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("Missing API key. Set OPENROUTER_API_KEY env var or pass --api_key.")

    if args.mode == "calibrate":
        run_calibrate(args, api_key)
    else:
        run_eval(args, api_key)


if __name__ == "__main__":
    main()
