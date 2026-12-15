"""Step 2: download the 16 chosen clips. No model is loaded."""

import csv
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "sample16_wan_hard.csv"
OUT_DIR = ROOT / "data" / "videos"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with SAMPLE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for index, row in enumerate(rows):
        path = OUT_DIR / f"{index:02d}.mp4"
        if path.exists() and path.stat().st_size > 0:
            print(f"skip {path.name} ({path.stat().st_size} bytes)")
            continue
        print(f"get {index:02d} {row['caption'][:70]}")
        urllib.request.urlretrieve(row["video_url"], path)
        print(f"  saved {path.name} ({path.stat().st_size} bytes)")

    print(f"done: {len(list(OUT_DIR.glob('*.mp4')))} videos in {OUT_DIR}")


if __name__ == "__main__":
    main()
