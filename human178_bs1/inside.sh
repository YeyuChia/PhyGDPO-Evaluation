#!/bin/bash
set -eo pipefail
source /ext3/miniforge3/bin/activate phygdpo
source "$ROOT/videophy-venv/bin/activate"
cd "$EVALDIR"
sha256sum eval_all_score_ddp_videophy2_trainset_score.py template.py mplug_owl_video/processing_mplug_owl.py
python - <<'PY'
from importlib.metadata import version
import torch,sys
print(sys.executable, "cuda", torch.cuda.is_available())
for p in ("torch","transformers","peft","decord","Pillow","pandas"):
    print(p,version(p))
if not torch.cuda.is_available(): raise SystemExit("No GPU")
PY
python eval_all_score_ddp_videophy2_trainset_score.py \
 -G 0 -k 1 -N 1 --batch_size 1 --num_frames 32 \
 --video_dir "$WORK/videos" --prompt_dir "$WORK/prompts" \
 --checkpoint "$ROOT/videophy_2_auto" --output_dir "$RUN"
