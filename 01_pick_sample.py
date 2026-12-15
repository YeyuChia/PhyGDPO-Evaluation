"""Step 1: read the public VideoPhy-2 score table and pick 16 Wan clips.

The table already contains human scores. This script does not download videos
and does not load a model. It only decides which 16 clips the next step will use.
"""

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "data" / "videophy2_test.csv"
SAMPLE = ROOT / "data" / "sample16_wan_hard.csv"

KEEP = [
    "caption",
    "video_url",
    "sa",
    "pc",
    "joint",
    "action",
    "is_hard",
    "model_name",
]


def main() -> None:
    with TABLE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    wan_hard = [r for r in rows if r["model_name"] == "wan" and r["is_hard"] == "1"]
    passed = [r for r in wan_hard if r["joint"] == "1"]
    failed = [r for r in wan_hard if r["joint"] == "0"]

    rng = random.Random(0)
    rng.shuffle(passed)
    rng.shuffle(failed)
    chosen = passed[:8] + failed[:8]
    chosen.sort(key=lambda r: (r["joint"], r["action"], r["caption"]))

    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    with SAMPLE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=KEEP)
        writer.writeheader()
        for row in chosen:
            writer.writerow({key: row[key] for key in KEEP})

    n_pass = sum(r["joint"] == "1" for r in wan_hard)
    print(f"wan hard clips: {len(wan_hard)}")
    print(f"human joint pass: {n_pass}/{len(wan_hard)} = {n_pass / len(wan_hard):.1%}")
    print(f"wrote {len(chosen)} clips to {SAMPLE}")
    print("8 of them passed the human test, 8 failed.")
    print("This 50% rate is only inside the sample. The full hard subset is 21.9%.")


if __name__ == "__main__":
    main()
