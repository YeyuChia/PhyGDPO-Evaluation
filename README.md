# PhyGDPO evaluation

NYU Science of Deep Learning course project on paired evaluation of Wan2.1-T2V-1.3B and PhyGDPO, judge agreement, and training checkpoints.

## Code

- The numbered Python scripts cover sampling, downloading, video scoring, and comparison with human labels.
- `data/` contains the local data preparation and generation scripts.
- `score_checkpoints_180.py`, `score_sft1000.py`, and the audit scripts cover checkpoint evaluation and scoring checks.
- `human178_bs1/` contains the Slurm job, container entry point, and comparison script for the human annotation study.
- `figures/draw.py` contains the diagram code.
- `Open-PhyGDPO/` contains selected source files from [Open-PhyGDPO](https://github.com/caiyuanhao1998/Open-PhyGDPO/tree/e51ad86203e27d6b4a2d392e17c280fdaa491d5e) and the local addition `DiffSynth-Studio/examples/wanvideo/model_training/train_sft.py`. Upstream code and licenses belong to the respective authors.

## Running the scripts

This is a source snapshot. Obtain the original upstream assets, tokenizers, model weights, videos, and evaluation tables separately. Review paths, Slurm account, and container settings before running on another machine. Supply API credentials through the environment. External scoring scripts can incur charges.
