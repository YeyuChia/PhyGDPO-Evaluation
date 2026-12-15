"""Expand judge calibration from 16 clips to all 178 human-labeled Wan Hard clips.

Reads data/videophy2_test.csv (VideoPhy-2 test set with human SA/PC/joint labels),
keeps model_name == "wan" and is_hard == "1", and writes:

  data/human178/human178.csv      one row per clip, row order = file index
  data/human178/videos/NNN.mp4    video for row NNN
  data/human178/prompts/NNN.txt   caption for row NNN (AutoEval wrapper input)

Column `split` is "selection" for the 16 clips already used to choose Gemini Flash
(data/sample16_wan_hard.csv) and "heldout" for the other 162. Report judge accuracy
on the held-out clips; the selection clips were used to pick the judge.

Usage:
  python 07_build_human178.py            # build CSV and download videos
  python 07_build_human178.py --no-download
"""

import argparse
import csv
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "data" / "videophy2_test.csv"
SAMPLE16 = ROOT / "data" / "sample16_wan_hard.csv"
OUT_DIR = ROOT / "data" / "human178"

FIELDS = ["index", "split", "caption", "video_url", "sa", "pc", "joint", "action", "is_hard", "model_name"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    with TABLE.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["model_name"] == "wan" and r["is_hard"] == "1"]
    with SAMPLE16.open(newline="", encoding="utf-8") as f:
        selection_urls = {r["video_url"] for r in csv.DictReader(f)}

    missing = selection_urls - {r["video_url"] for r in rows}
    if missing:
        raise SystemExit(f"{len(missing)} selection clips not found in the Wan Hard table")

    # Deterministic order: selection clips first, then held-out, each sorted by URL.
    rows.sort(key=lambda r: (r["video_url"] not in selection_urls, r["video_url"]))

    (OUT_DIR / "videos").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "prompts").mkdir(parents=True, exist_ok=True)

    with (OUT_DIR / "human178.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for idx, r in enumerate(rows):
            split = "selection" if r["video_url"] in selection_urls else "heldout"
            writer.writerow({"index": idx, "split": split, **{k: r[k] for k in FIELDS[2:]}})
            (OUT_DIR / "prompts" / f"{idx:03d}.txt").write_text(r["caption"].strip(), encoding="utf-8")

    n_sel = sum(r["video_url"] in selection_urls for r in rows)
    n_pass = sum(r["joint"] == "1" for r in rows)
    print(f"wan hard clips: {len(rows)} (selection {n_sel}, held-out {len(rows) - n_sel})")
    print(f"human joint pass: {n_pass}/{len(rows)} = {n_pass / len(rows):.1%}")

    if args.no_download:
        return
    failed = []
    for idx, r in enumerate(rows):
        path = OUT_DIR / "videos" / f"{idx:03d}.mp4"
        if path.exists() and path.stat().st_size > 0:
            continue
        try:
            # Percent-encode non-ASCII characters (e.g. an em dash) but keep URL syntax intact.
            url = urllib.parse.quote(r["video_url"], safe=":/?&=%;,+()'!*~@#$")
            urllib.request.urlretrieve(url, path)
            print(f"got {idx:03d} ({path.stat().st_size // 1024} KB)")
        except Exception as e:  # keep going; report at the end
            path.unlink(missing_ok=True)
            failed.append((idx, str(e)))
            print(f"FAILED {idx:03d}: {e}")
    have = len(list((OUT_DIR / "videos").glob("*.mp4")))
    print(f"done: {have}/{len(rows)} videos in {OUT_DIR / 'videos'}")
    if failed:
        print(f"{len(failed)} downloads failed; rerun to retry: {[i for i, _ in failed]}")


if __name__ == "__main__":
    main()
