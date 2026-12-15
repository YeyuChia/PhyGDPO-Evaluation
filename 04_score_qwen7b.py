"""Independent VLM evaluator using Qwen2.5-VL-7B-Instruct (bfloat16, deterministic).

Supports two modes:
  1. calibrate: score human-annotated VideoPhy-2 clips (e.g. sample16_wan_hard.csv)
                and report judge-human agreement before running full evaluation.
  2. eval:      score generated videos (e.g. 180 Hard prompts) with automatic resume.

Example (Step 1 - calibrate on 16 human-labeled clips, ~30s on 1 GPU):
  python 04_score_qwen7b.py --mode calibrate \
      --input_csv data/sample16_wan_hard.csv \
      --video_dir data/videos \
      --output_csv data/sample16_qwen7b_scores.csv

Example (Step 2 - evaluate generated videos, ~5 min per 180 videos on 1 GPU):
  python 04_score_qwen7b.py --mode eval \
      --input_csv data/hard180_prompts.csv \
      --video_dir /home/yc7720/phygdpo/eval_hard/base_seed0 \
      --output_csv /home/yc7720/phygdpo/eval_hard/qwen7b_base_seed0.csv
"""

import argparse
import csv
import math
import re
from pathlib import Path

import av
import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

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


def load_model(model_id: str):
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_id)
    model.eval()
    return model, processor


def sample_frames(video_path: Path, n: int = 16):
    container = av.open(str(video_path))
    frames = [frame.to_image() for frame in container.decode(video=0)]
    container.close()
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    if len(frames) <= n:
        chosen = frames
    else:
        indexes = [round(i * (len(frames) - 1) / (n - 1)) for i in range(n)]
        chosen = [frames[i] for i in indexes]
    return [img.convert("RGB") for img in chosen]


def score_one(
    model,
    processor,
    video_path: Path,
    caption: str,
    num_frames: int = 16,
    max_pixels: int = 360 * 420,
) -> tuple[int | None, int | None, str]:
    frames = sample_frames(video_path, n=num_frames)
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": frames,
                    "sample_fps": 2.0,
                    "max_pixels": max_pixels,
                },
                {"type": "text", "text": PROMPT_TEMPLATE.format(caption=caption)},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
        )
    trimmed = output_ids[:, inputs["input_ids"].shape[1] :]
    reply = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
    sa, pc = parse_scores(reply)
    return sa, pc, reply


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else float("nan")


def run_calibrate(args, model, processor):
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
    results = []
    tp = tn = fp = fn = 0
    h_sas, m_sas, h_pcs, m_pcs = [], [], [], []

    for idx, row in enumerate(rows):
        vp = video_dir / f"{idx:02d}.mp4"
        if not vp.is_file():
            vp = video_dir / f"{idx:03d}.mp4"
        sa, pc, reply = score_one(model, processor, vp, row["caption"], num_frames=args.num_frames)
        joint = int(sa is not None and pc is not None and sa >= 4 and pc >= 4)
        h_sa, h_pc, h_j = int(float(row["sa"])), int(float(row["pc"])), int(float(row["joint"]))

        if sa is not None and pc is not None:
            h_sas.append(h_sa); m_sas.append(sa)
            h_pcs.append(h_pc); m_pcs.append(pc)
            if h_j == 1 and joint == 1: tp += 1
            elif h_j == 0 and joint == 0: tn += 1
            elif h_j == 0 and joint == 1: fp += 1
            elif h_j == 1 and joint == 0: fn += 1

        print(f"[{idx:02d}] model(sa={sa}, pc={pc}, j={joint}) vs human(sa={h_sa}, pc={h_pc}, j={h_j})", flush=True)
        results.append({
            "index": idx,
            "caption": row["caption"],
            "human_sa": h_sa,
            "human_pc": h_pc,
            "human_joint": h_j,
            "model_sa": sa if sa is not None else "",
            "model_pc": pc if pc is not None else "",
            "model_joint": joint if (sa is not None and pc is not None) else "",
            "reply": reply,
        })
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(results)

    n = tp + tn + fp + fn
    acc = (tp + tn) / n if n else 0.0
    print("\n=== Judge-Human Calibration Summary ===", flush=True)
    print(f"Valid scored : {n}/{len(rows)}", flush=True)
    print(f"Joint Acc    : {tp + tn}/{n} ({acc:.1%}) | TP={tp} TN={tn} FP={fp} FN={fn}", flush=True)
    print(f"SA mean      : model={sum(m_sas)/n:.2f} vs human={sum(h_sas)/n:.2f} | Pearson r={pearson(m_sas, h_sas):.3f}", flush=True)
    print(f"PC mean      : model={sum(m_pcs)/n:.2f} vs human={sum(h_pcs)/n:.2f} | Pearson r={pearson(m_pcs, h_pcs):.3f}", flush=True)
    print(f"Saved -> {out_path}", flush=True)


def run_eval(args, model, processor):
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
        print(f"Resuming: {len(done)} already scored in {out_path}", flush=True)

    results = list(done.values())
    for row in rows:
        orig_idx = str(row["idx"]).strip()
        if orig_idx in done:
            continue
        vp = video_dir / f"{orig_idx}.mp4"
        if not vp.is_file():
            print(f"[Skip] missing video: {vp}", flush=True)
            continue
        sa, pc, reply = score_one(model, processor, vp, row["caption"], num_frames=args.num_frames)
        joint = int(sa is not None and pc is not None and sa >= 4 and pc >= 4)
        print(f"[{orig_idx}] sa={sa} pc={pc} joint={joint}", flush=True)
        rec = {
            "videopath": str(vp),
            "caption": row["caption"],
            "orig_idx": orig_idx,
            "sa_score": sa if sa is not None else "",
            "pc_score": pc if pc is not None else "",
            "joint_score": joint if (sa is not None and pc is not None) else "",
            "raw_reply": reply,
        }
        results.append(rec)
        done[orig_idx] = rec
        # Incremental save for crash/NODE_FAIL safety
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(sorted(results, key=lambda x: x["orig_idx"]))

    valid = [r for r in results if r["sa_score"] != "" and r["pc_score"] != ""]
    n = len(valid)
    if n:
        jp = sum(int(r["joint_score"]) for r in valid)
        mean_sa = sum(int(r["sa_score"]) for r in valid) / n
        mean_pc = sum(int(r["pc_score"]) for r in valid) / n
        print(f"\n=== Eval Summary ({out_path.name}) ===", flush=True)
        print(f"Joint pass : {jp}/{n} ({jp/n:.2%})", flush=True)
        print(f"Mean SA    : {mean_sa:.2f} | Mean PC: {mean_pc:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["calibrate", "eval"], required=True)
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--model_id", default=DEFAULT_MODEL)
    parser.add_argument("--num_frames", type=int, default=16)
    args = parser.parse_args()

    print(f"Loading {args.model_id}...", flush=True)
    model, processor = load_model(args.model_id)
    print("Model ready.", flush=True)

    if args.mode == "calibrate":
        run_calibrate(args, model, processor)
    else:
        run_eval(args, model, processor)


if __name__ == "__main__":
    main()
