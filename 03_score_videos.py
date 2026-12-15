"""Step 3: score the 16 downloaded clips with a small vision-language model.

The model is Qwen2.5-VL-3B in 4-bit so it fits in an 8GB laptop GPU.
It is a different model family from the VideoCon judge used by PhyGDPO,
so its scores are an independent check against the human labels.
"""

import csv
import re
from pathlib import Path

import av
import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "sample16_wan_hard.csv"
VIDEO_DIR = ROOT / "data" / "videos"
OUT = ROOT / "data" / "sample16_scores.csv"
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

PROMPT = """You score one generated video against its caption. Use integers from 1 to 5.

sa = semantic adherence: 5 means the video clearly shows the caption, 1 means it does not.
pc = physical commonsense: 5 means the motion and objects behave physically, 1 means they do not.

Caption: {caption}

Reply in exactly this form and nothing else:
sa: N
pc: N
"""


def parse_scores(text: str) -> tuple[int | None, int | None]:
    sa = re.search(r"sa\s*[:=]\s*([1-5])", text, re.I)
    pc = re.search(r"pc\s*[:=]\s*([1-5])", text, re.I)
    return (int(sa.group(1)) if sa else None, int(pc.group(1)) if pc else None)


def load_model():
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=quant,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model.eval()
    return model, processor


def sample_frames(video_path: Path, n: int = 8):
    """Take n evenly spaced frames. PyAV reads the file directly."""
    container = av.open(str(video_path))
    frames = [frame.to_image() for frame in container.decode(video=0)]
    container.close()
    if not frames:
        raise RuntimeError(f"no frames in {video_path}")
    if len(frames) <= n:
        chosen = frames
    else:
        indexes = [round(i * (len(frames) - 1) / (n - 1)) for i in range(n)]
        chosen = [frames[i] for i in indexes]
    return [image.convert("RGB") for image in chosen]


def score_one(model, processor, video_path: Path, caption: str) -> tuple[int | None, int | None, str]:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": sample_frames(video_path),
                    "sample_fps": 2.0,
                    "max_pixels": 360 * 420,
                },
                {"type": "text", "text": PROMPT.format(caption=caption)},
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
    )
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=32)
    trimmed = output_ids[:, inputs["input_ids"].shape[1] :]
    reply = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
    sa, pc = parse_scores(reply)
    return sa, pc, reply


def main() -> None:
    with SAMPLE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print("loading model...", flush=True)
    model, processor = load_model()
    print("model ready", flush=True)

    fields = [
        "index",
        "caption",
        "human_sa",
        "human_pc",
        "human_joint",
        "model_sa",
        "model_pc",
        "model_joint",
        "reply",
    ]
    results = []
    for index, row in enumerate(rows):
        video_path = VIDEO_DIR / f"{index:02d}.mp4"
        print(f"scoring {index:02d}: {row['caption'][:60]}", flush=True)
        sa, pc, reply = score_one(model, processor, video_path, row["caption"])
        joint = int(sa is not None and pc is not None and sa >= 4 and pc >= 4)
        print(f"  model sa={sa} pc={pc} | human sa={row['sa']} pc={row['pc']} | {reply}", flush=True)
        results.append(
            {
                "index": index,
                "caption": row["caption"],
                "human_sa": row["sa"],
                "human_pc": row["pc"],
                "human_joint": row["joint"],
                "model_sa": sa if sa is not None else "",
                "model_pc": pc if pc is not None else "",
                "model_joint": joint if sa is not None and pc is not None else "",
                "reply": reply,
            }
        )
        with OUT.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
