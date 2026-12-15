"""Offline, read-only pilot check. Run with Python 3 in the HPC project root."""
import csv
import hashlib
import os
import sys
from pathlib import Path

# Reference generated from the 16 local files verified against the VideoPhy-2 URLs.
REF = {'A baseball player throws a ball overhead; it passes through a hoop.': ['00.mp4', '8cddf12ceb430dc6c45da5a7a6173e3e5433d661a0a506f6e1301c182f0b9ce3', 3, 2], "A baseball player throws a fastball; the ball leaves their hand and travels towards the catcher's mitt.": ['01.mp4', '747e27cd8d28983634c0bdf5789c3cfdf5c03b0ce1c2cea9d72a1618a9b37ce6', 3, 2], 'A player kicks a soccer ball which hits a lamp post, the ball rebounding at an angle.': ['02.mp4', '4bf3f0cdaf62cc9226fff32dfcb8a588033a454fe589485c99d7317f19f4ffd4', 2, 2], 'A lemon is cut in half then each half is peeled, revealing the inner flesh and seeds.': ['03.mp4', '82504decef97833356038f0d33311949617de09d50fe445c86bd7ac0ec71b563', 4, 2], 'A player rides their horse, preparing to strike the ball, their mallet poised.': ['04.mp4', '00cf78b7a37f4c27771f9e2ecfc38b76bb949be1d3111006542fedd19b494b79', 4, 2], 'Two players collide while attempting to hit the ball, their mallets clashing.': ['05.mp4', 'a9f4795e3d4527e5cf124204366b7b4e4d356923bfde63e62bfaa02d8bffd895', 4, 3], 'A person tips a beer stein, pouring the remaining beer into a waiting shot glass.': ['06.mp4', 'b2dd331a5e0579d80e7b221ef0f0ad5932e78fd0aea89b02748d566a6d034e5d', 4, 3], 'A child swings a toy hammer, hitting a plastic toy, causing it to fall.': ['07.mp4', '6149459d11065fe96dc3c312eb9801b61b973ce69c1190d7181274d90df693bb', 3, 2], 'A person uses a low heat setting on the hairdryer to gently dry their fine hair.': ['08.mp4', '55b72a33efac939f8ecf0b4ad589325480c79769354660f42a8e84a5d06c6e6a', 3, 3], 'A person folds a damp cloth napkin, smoothing out wrinkles to make a flat rectangle.': ['09.mp4', '7555b3663a5a2a7c27330faad816d595c41d46c61d630e6c73e484c4b72ae523', 4, 3], 'A large, orange plastic egg is rolled up a plastic slide, then rolls down, ending at the bottom.': ['10.mp4', '7a686c1c6170f4c22bbfad379f5b94c6bcf74c7f8326c0e658f40ba7442e4da0', 3, 2], 'A person uses a funnel to pour beer from a large container into a smaller container.': ['11.mp4', '1bde61bafb87dd59bbc98f137fd0a3a718b0c45ba06b57a853961bbbf6246178', 4, 3], 'A hand pushes a large ceramic vase near the edge of a table; it tilts sharply but remains upright.': ['12.mp4', '57fb340f7059ff5ee2151cf3bc49f5ba393202fe6354982f368cf38f4c43f8f2', 5, 3], 'A strong hand rips a piece of fabric, revealing the inner fibers of the material.': ['13.mp4', '28c84b22a51e4599891fadee95195e36127684b8361036b9f7b4650a27a25002', 4, 3], 'A volleyball is spiked downward; it hits the ground forcefully.': ['14.mp4', 'a75f19dd1ed5a1636f440ff680adfd780d72bc84109a3f2942d6d6308850aa1b', 3, 2], 'A sledgehammer is swung at a wooden fence post, causing it to break and fall to the ground.': ['15.mp4', '546fca6fee696e2c4004a74a74d0118abe6904a07523aa99ffe41b709ba42327', 3, 3]}
root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
skip = {".venv", ".git", ".cache", "node_modules", "site-packages", "__pycache__",
        "videophy-venv", ".ipynb_checkpoints", "models", "checkpoints", "_site"}
def norm(x):
    return " ".join(x.split())

def check(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if not any("score" in c.lower() or "sa" == c.lower() or "pc" == c.lower() for c in fields):
            return
        rows = list(reader)
    matches = [(r, REF[norm(r.get("caption") or "")]) for r in rows
               if norm(r.get("caption") or "") in REF]
    if len(rows) != 16 and not (matches and len(rows) <= 32):
        return
    print("\n", p, "rows", len(rows), "pilot captions", len(set(a[0] for r,a in matches)), flush=True)
    print("columns", ",".join(fields)[:220])
    if not matches:
        return
    verified = missing = mismatch = 0
    for row, ref in matches:
        name = row.get("videopath") or row.get("video_path") or ""
        if not name or "://" in name:
            missing += 1
            continue
        path = Path(name)
        paths = [path] if path.is_absolute() else [p.parent/path, root/path]
        for fp in paths:
            fp = fp.resolve()
            if root in fp.parents and fp.is_file() and fp.suffix.lower()==".mp4" and fp.stat().st_size<30000000:
                if hashlib.sha256(fp.read_bytes()).hexdigest()==ref[1]:
                    verified += 1
                else:
                    mismatch += 1
                break
        else:
            missing += 1
    print("MP4 matched to caption:", verified, "different:", mismatch, "unavailable:", missing)
    for sa,pc in [('sa_score','pc_score'),('sa_pred_score','pc_pred_score'),('sa','pc')]:
        if sa not in fields or pc not in fields:
            continue
        a,b = [float(r[sa]) for r,t in matches],[float(r[pc]) for r,t in matches]
        print(sa, sum(a)/len(a),pc,sum(b)/len(b),"pass",sum(min(x,y)>=4 for x,y in zip(a,b)))
        print("ID | file SA PC | published SA PC")
        for i,(r,t) in enumerate(matches):
            print(t[0],a[i],b[i],"|",t[2],t[3])
    if "score" in fields:
        print("single-task scores",[(ref[0],r["score"]) for r,ref in matches])
print("Searching",root)
for folder, dirs, files in os.walk(str(root)):
    dirs[:] = [d for d in dirs if d not in skip]
    for name in files:
        f = Path(folder)/name
        try:
            if name.lower().endswith(".csv") and not f.is_symlink() and f.stat().st_size<5000000:
                check(f)
        except (OSError, UnicodeError, csv.Error, ValueError, TypeError) as e:
            print("Skipped", f, type(e).__name__)
print("Done")
