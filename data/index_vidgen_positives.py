"""Map PhyGDPO 1.3B orig_idx values to VidGen zip members via HTTP Range."""
import csv
import json
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "Open-PhyGDPO/PhyAugPipe/videophy/evaluated_score/train_part_0_1.3B_seed_0/final.csv"
OUT = ROOT / "data/vidgen_positive_index.json"
BASE = "https://huggingface.co/datasets/Fudan-FUXI/VIDGEN-1M/resolve/main/VidGen_video_{}.zip"


def ids():
    with CSV.open(encoding="utf-8", newline="") as f:
        return {row["orig_idx"] for row in csv.DictReader(f)}


def fetch(url, start, end, tries=4):
    last = None
    spec = f"bytes={start}-" if end == "" else f"bytes={start}-{end}"
    for i in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"Range": spec, "User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:
            last = e
            time.sleep(1.5 * (i + 1))
    raise last


def scan(zip_i, wanted):
    url = BASE.format(zip_i)
    try:
        tail = fetch(url, -22, "")
    except Exception as e:
        return zip_i, [], str(e)
    if tail[:4] != b"PK\x05\x06":
        return zip_i, [], "no eocd"
    cd_size = struct.unpack_from("<I", tail, 12)[0]
    # The stored offset is not reliable on this host; the directory sits directly before EOCD.
    cd = fetch(url, -(22 + cd_size), -23)
    hits = []
    p = 0
    while p + 46 <= len(cd):
        if cd[p : p + 4] != b"PK\x01\x02":
            break
        cs, us, nlen, elen, clen, _disk, _iattr, _eattr, loff = struct.unpack_from(
            "<II5H2I", cd, p + 20
        )
        name = cd[p + 46 : p + 46 + nlen].decode("utf-8", "replace")
        stem = name[:-4] if name.endswith(".mp4") else name
        if stem in wanted:
            hits.append(
                {
                    "orig_idx": stem,
                    "zip": zip_i,
                    "name": name,
                    "local_offset": loff,
                    "comp_size": cs,
                    "uncomp_size": us,
                    "name_len": nlen,
                }
            )
        p += 46 + nlen + elen + clen
    return zip_i, hits, None


def main():
    wanted = ids()
    found = {}
    errors = []
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(scan, i, wanted) for i in range(2048)]
        done = 0
        for fut in as_completed(futs):
            zip_i, hits, err = fut.result()
            done += 1
            if err:
                errors.append({"zip": zip_i, "error": err})
            for h in hits:
                found[h["orig_idx"]] = h
            if done % 100 == 0 or done == 2048:
                print(f"scanned {done}/2048 found {len(found)}/{len(wanted)} errors {len(errors)}", flush=True)
    missing = sorted(wanted - set(found))
    payload = {
        "found": len(found),
        "missing": missing,
        "errors": errors[:30],
        "bytes": sum(h["comp_size"] for h in found.values()),
        "items": found,
    }
    OUT.write_text(json.dumps(payload), encoding="utf-8")
    print("wrote", OUT, "bytes", payload["bytes"], "missing", len(missing))


if __name__ == "__main__":
    main()
