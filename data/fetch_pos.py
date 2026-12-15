import csv, json, struct, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

csv_path = Path("/home/yc7720/phygdpo/Open-PhyGDPO/PhyAugPipe/videophy/evaluated_score/train_part_0_1.3B_seed_0/final.csv")
out = Path("/home/yc7720/phygdpo/Open-PhyGDPO/PhyAugPipe/T2V_data/VIDGEN-1M_unzip")
ckpt = Path("/home/yc7720/phygdpo/fetch_pos_ckpt.jsonl")
out.mkdir(parents=True, exist_ok=True)
base = "https://huggingface.co/datasets/Fudan-FUXI/VIDGEN-1M/resolve/main/VidGen_video_{}.zip"
wanted = {r["orig_idx"] for r in csv.DictReader(csv_path.open())}
print("need", len(wanted), flush=True)

done_zips = set()
found = {}
if ckpt.exists():
    for line in ckpt.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        done_zips.add(row["zip"])
        for stem, loff, cs in row["hits"]:
            found[stem] = (row["zip"], loff, cs)
print("resume zips", len(done_zips), "found", len(found), flush=True)

def get(url, start, end=None):
    if end is None and int(start) < 0:
        spec = "bytes=%s" % start
    elif end is None:
        spec = "bytes=%s-" % start
    else:
        spec = "bytes=%s-%s" % (start, end)
    err = None
    for i in range(3):
        try:
            req = urllib.request.Request(url, headers={"Range": spec, "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read(), r.headers.get("Content-Range", "")
        except Exception as e:
            err = e
            time.sleep(1.0 * (i + 1))
    raise err

def scan(i):
    url = base.format(i)
    try:
        tail, cr = get(url, -22)
    except Exception:
        return i, []
    if len(tail) < 22 or tail[:4] != b"PK" + bytes([5, 6]):
        return i, []
    total = int(cr.split("/")[-1])
    cd_size = struct.unpack_from("<I", tail, 12)[0]
    eocd = total - 22
    try:
        cd, _ = get(url, eocd - cd_size, eocd - 1)
    except Exception:
        return i, []
    hits = []
    p = 0
    while p + 46 <= len(cd) and cd[p:p + 4] == b"PK" + bytes([1, 2]):
        cs, us, nlen, elen, clen, disk, iattr, eattr, loff = struct.unpack_from("<II5H2I", cd, p + 20)
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        stem = name[:-4] if name.endswith(".mp4") else ""
        if stem in wanted:
            hits.append((stem, loff, cs))
        p += 46 + nlen + elen + clen
    return i, hits

def save_one(stem, i, loff, cs):
    dest = out / ("%s.mp4" % stem)
    if dest.exists() and dest.stat().st_size > 1000:
        return "skip"
    url = base.format(i)
    hdr, _ = get(url, loff, loff + 29)
    sig, ver, flag, method, t, d, crc, lcs, lus, nlen, elen = struct.unpack("<IHHHHHIIIHH", hdr)
    start = loff + 30 + nlen + elen
    size = lcs if lcs else cs
    comp, _ = get(url, start, start + size - 1)
    raw = comp if method == 0 else zlib.decompress(comp, -15)
    if raw[4:8] != b"ftyp":
        raise RuntimeError("not mp4 %s" % stem)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(raw)
    tmp.rename(dest)
    return len(raw)

todo = [i for i in range(2048) if i not in done_zips]
print("left", len(todo), flush=True)
scanned = len(done_zips)
saved = 0
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(scan, i) for i in todo]
    for fut in as_completed(futs):
        i, hits = fut.result()
        kept = []
        failed = False
        for stem, loff, cs in hits:
            if stem in found:
                continue
            try:
                save_one(stem, i, loff, cs)
                found[stem] = (i, loff, cs)
                kept.append([stem, loff, cs])
                saved += 1
            except Exception as e:
                failed = True
                print("fail", stem, e, flush=True)
        if not failed:
            with ckpt.open("a") as f:
                f.write(json.dumps({"zip": i, "hits": kept}) + "\n")
        scanned += 1
        if scanned % 10 == 0 or scanned == 2048 or len(found) == len(wanted):
            print("scanned %s/2048 found %s/%s saved %s" % (scanned, len(found), len(wanted), saved), flush=True)
        if len(found) >= len(wanted):
            break

missing = sorted(wanted - set(found))
Path("/home/yc7720/phygdpo/missing_positive.txt").write_text("\n".join(missing))
print("DONE found", len(found), "missing", len(missing), "files", len(list(out.glob('*.mp4'))), flush=True)
