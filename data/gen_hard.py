"""Generate the 180 VideoPhy-2 hard prompts with base Wan and the trained LoRA.

Skips mp4 files that are already on disk, so a killed job can be submitted again.
"""

import csv
import importlib.util
import os

import lightning as pl
import torch
from lightning.pytorch.strategies import ModelParallelStrategy

PROMPTS = "/home/yc7720/phygdpo/eval_hard/hard180_prompts.csv"
BASE_OUT = "/home/yc7720/phygdpo/eval_hard/base"
LORA_OUT = "/home/yc7720/phygdpo/eval_hard/lora"
MODEL_DIR = "/home/yc7720/phygdpo/Wan2.1-T2V-1.3B"
LORA_PATH = "/home/yc7720/phygdpo/train_phy/Wan2.1-T2V-1.3B_PhyGDPO/step-0003000.safetensors"
STUDIO = "/home/yc7720/phygdpo/Open-PhyGDPO/DiffSynth-Studio"
BASE_PY = STUDIO + "/examples/wanvideo/wan_1.3B_tensor_parallel.py"
LORA_PY = STUDIO + "/examples/wanvideo/model_training/validate_lora/Wan2.1-T2V-1.3B_tensor_parallel_PhyGDPO.py"
STEPS = 20
SEED = 0
NEGATIVE = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, "
    "JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, "
    "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
    "still picture, messy background, three legs, many people in the background, "
    "walking backwards"
)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_prompts():
    with open(PROMPTS, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pending(rows, folder):
    os.makedirs(folder, exist_ok=True)
    left = []
    for row in rows:
        path = os.path.join(folder, row["idx"] + ".mp4")
        if os.path.isfile(path) and os.path.getsize(path) > 1000:
            continue
        left.append((row, path))
    return left


def run_one(module, model, tasks):
    if not tasks:
        print("nothing left", flush=True)
        return
    world = torch.cuda.device_count()
    if world < 1 or 1536 % world or 8960 % world:
        raise ValueError("need 1 visible GPU, got %s" % world)
    loader = torch.utils.data.DataLoader(
        module.ToyDataset(tasks), collate_fn=lambda x: x
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=world,
        strategy=ModelParallelStrategy(),
        logger=False,
        enable_checkpointing=False,
    )
    trainer.test(model, loader)


def main():
    rows = read_prompts()
    print("prompts", len(rows), flush=True)
    base_left = pending(rows, BASE_OUT)
    lora_left = pending(rows, LORA_OUT)
    print("base left", len(base_left), "lora left", len(lora_left), flush=True)

    if base_left:
        base_mod = load_module(BASE_PY, "wan_base_gen")
        tasks = []
        for row, path in base_left:
            tasks.append({
                "prompt": row["caption"],
                "negative_prompt": NEGATIVE,
                "num_inference_steps": STEPS,
                "seed": SEED,
                "tiled": False,
                "output_path": path,
            })
        print("start base", len(tasks), flush=True)
        run_one(base_mod, base_mod.LitWan13B(model_dir=MODEL_DIR), tasks)

    if lora_left:
        lora_mod = load_module(LORA_PY, "wan_lora_gen")
        tasks = []
        for row, path in lora_left:
            tasks.append({
                "prompt": row["caption"],
                "negative_prompt": NEGATIVE,
                "num_inference_steps": STEPS,
                "seed": SEED,
                "tiled": False,
                "output_path": path,
            })
        print("start lora", len(tasks), flush=True)
        run_one(
            lora_mod,
            lora_mod.LitWan13B(model_dir=MODEL_DIR, lora_path=LORA_PATH),
            tasks,
        )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
