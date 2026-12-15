import csv, sys, math
from pathlib import Path
from collections import Counter

def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def ranks(a):
    counts = Counter(a)
    maps, i = {}, 0
    for x in sorted(counts):
        maps[x] = i + (counts[x] - 1) / 2
        i += counts[x]
    return [maps[x] for x in a]

def corr(a,b):
    x=[u-sum(a)/len(a) for u in a]
    y=[u-sum(b)/len(b) for u in b]
    den=math.sqrt(sum(t*t for t in x)*sum(t*t for t in y))
    return sum(u*v for u,v in zip(x,y))/den if den else float("nan")

def compare(rows,label):
    n=len(rows)
    print("\n---",label,"n =",n,"---")
    for source in ("human","official","hpc"):
        sa,pc,j=([r[source+"_"+k] for r in rows] for k in ("sa","pc","joint"))
        print("%s SA=%.3f PC=%.3f joint=%d/%d (%.2f%%)"%(source,sum(sa)/n,sum(pc)/n,sum(j),n,100*sum(j)/n))
    for k in ("sa","pc"):
        for target in ("official_sa","official_pc","human_"+k):
            a,b=([r[key] for r in rows] for key in ("hpc_"+k,target))
            print("HPC %s vs %-12s exact=%d/%d Pearson=%.3f Spearman=%.3f"%(k,target,sum(x==y for x,y in zip(a,b)),n,corr(a,b),corr(ranks(a),ranks(b))))
    counts=Counter()
    for r in rows:
        a,b=r["hpc_sa"],r["hpc_pc"]
        c,d=r["official_sa"],r["official_pc"]
        direct=abs(a-c)+abs(b-d)
        swap=abs(a-d)+abs(b-c)
        counts["direct" if direct<swap else "swapped" if swap<direct else "tie"]+=1
    print("Closer by total absolute error: direct=%d swapped=%d tie=%d"%(counts["direct"],counts["swapped"],counts["tie"]))
    print("Joint matches official:",sum(r["hpc_joint"]==r["official_joint"] for r in rows),"/",n)
    tp,tn,fp,fn=[sum((r["human_joint"],r["hpc_joint"])==p for r in rows) for p in [(1,1),(0,0),(0,1),(1,0)]]
    print("HPC vs human TP=%d TN=%d FP=%d FN=%d balanced accuracy=%.3f"%(tp,tn,fp,fn,(tp/(tp+fn)+tn/(tn+fp))/2))

def main(path):
    ref=read(Path(__file__).with_name("reference.csv"))
    result=read(path)
    index={int(r["orig_idx"]):r for r in result}
    if len(result)!=178 or len(ref)!=178 or set(index)!=set(range(178)):
        raise SystemExit("Missing or duplicate IDs")
    for r in ref:
        i=int(r["index"])
        p=index[i]
        if p["caption"].strip()!=r["caption"].strip() or Path(p["videopath"]).name!="%03d.mp4"%i:
            raise SystemExit("Video/caption mismatch %d"%i)
        for key in ("sa","pc","joint"):
            r["hpc_"+key]=p[key+"_score"]
        for s in ("hpc","official","human"):
            for k in ("sa","pc","joint"):
                v=float(r[s+"_"+k])
                if not v.is_integer():raise SystemExit("Non-integer score")
                r[s+"_"+k]=int(v)
            a,b,j=[r[s+"_"+k] for k in ("sa","pc","joint")]
            if not (1<=a<=5 and 1<=b<=5 and j==int(min(a,b)>=4)):
                raise SystemExit("Invalid %s score at %03d: %s. Inspect raw slice1.csv"%(s,i,(a,b,j)))
    for group in ("all","selection","heldout"):
        compare([r for r in ref if group=="all" or r["split"]==group],group)
    dest=path.with_name("paired178.csv")
    with dest.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(ref[0]))
        w.writeheader()
        w.writerows(ref)
    print("Saved",dest)
if __name__=="__main__":
    main(Path(sys.argv[1]))
