"""Audit the public VideoPhy-2 score columns and prepare a small offline pilot audit."""
import csv
import hashlib
import statistics as st
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def read(file):
    with (DATA / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(file, rows):
    with (DATA / file).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scores(row, suffix):
    sa, pc, joint = (float(row[k + suffix]) for k in ("sa", "pc", "joint"))
    assert joint == (sa >= 4 and pc >= 4)
    return sa, pc, joint


def summarize(label, rows):
    sa, pc, joint, a, b, passed = zip(*rows)
    corr = lambda x, y: round(st.correlation(x, y), 5)
    return dict(group=label, n=len(rows), human_pass=int(sum(joint)),
                auto_pass=int(sum(passed)), auto_sa_vs_human_sa=corr(a, sa),
                auto_sa_vs_human_pc=corr(a, pc), auto_pc_vs_human_sa=corr(b, sa),
                auto_pc_vs_human_pc=corr(b, pc))


def main():
    human = read("videophy2_test.csv")
    auto = read("videophy2_autoeval_scores.csv")
    by_url = {r["video_url"]: r for r in auto}
    truth = {r["video_url"]: r for r in human}
    assert len(by_url) == len(auto) == len(human) == len(truth)
    assert by_url.keys() == truth.keys()
    groups = {"all": [], "wan_hard": [], "pilot16": []}
    for url, h in truth.items():
        a = by_url[url]
        assert (a["model_name"], a["caption"]) == (h["model_name"], h["caption"])
        pair = scores(h, "") + scores(a, "_pred_score")
        groups["all"].append(pair)
        groups.setdefault(h["model_name"], []).append(pair)
        if h["model_name"] == "wan" and h["is_hard"] == "1":
            groups["wan_hard"].append(pair)
    pilot = []
    for i, h in enumerate(read("sample16_wan_hard.csv")):
        url = h["video_url"]
        assert all(truth[url][k] == v for k, v in h.items())
        sa, pc, joint = scores(h, "")
        a, b, j = scores(by_url[url], "_pred_score")
        groups["pilot16"].append((sa, pc, joint, a, b, j))
        file = DATA / "videos" / f"{i:02d}.mp4"
        pilot.append(dict(file=file.name, caption=h["caption"], url=url,
                          sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                          human_sa=sa, human_pc=pc, human_joint=joint,
                          official_sa=a, official_pc=b, official_joint=j))
    assert len({x["sha256"] for x in pilot}) == len(pilot) == 16
    write("pilot16_verified_reference.csv", pilot)
    summary = [summarize(k, v) for k, v in groups.items()]
    write("videophy_score_column_audit.csv", summary)
    for row in summary:
        print(*row.values())


if __name__ == "__main__":
    main()
