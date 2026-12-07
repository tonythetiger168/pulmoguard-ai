import json, random, sys
sys.path.insert(0, "/home/user/pulmoguard-ai")
from src.report.adapters import load_tracks
from src.report import build_report
studies = load_tracks(sys.argv[1])
by = {}
bad = []
for uid, s in studies.items():
    try:
        rep = build_report(s, 0.5)
    except TypeError:
        bad.append(uid); continue
    by.setdefault((rep["exam_category"], s.baseline), []).append(rep)
print('build errors', len(bad)); print({k: len(v) for k, v in sorted(by.items())})
rng = random.Random(0)
plan = {("1",True):4,("1",False):4,("2",True):4,("2",False):6,("3",True):4,("3",False):4,
        ("4A",True):6,("4A",False):6,("4B",True):6,("4B",False):6}
out = []
for k, n in plan.items():
    pool = by.get(k, [])
    out += rng.sample(pool, min(n, len(pool)))
print(len(out))
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False)
