"""Compare finished episodes only. Count one vote per seed and retain overlapping flags."""
import csv
import json
from pathlib import Path
from statistics import mean
from summarize import report

groups = [
    ("baseline", "panel", "newbase"),
    ("first", "first", "newfirst"),
    ("speed7", "speed7", None),
    ("adaptive", "adaptive", None),
    ("calibrated", "calibrated", None),
    ("limits", "limits", None),
    ("road", "road", "road"),
]

def load(name):
    path = Path("../ctbr_review/panel.jsonl" if name == "panel" else name + ".jsonl")
    raw = list(map(json.loads, path.read_text().splitlines()))
    per_seed = {}
    for summary in report(path):
        seed = summary["seed"]
        lines = [r for r in raw if r["seed"] == seed]
        assert [r["t"] for r in lines] == list(range(1,len(lines)+1)), (name, seed)
        assert all(not (r["term"] or r["trunc"]) for r in lines[:-1])
        end = lines[-1]
        assert end["term"] or end["trunc"], (name, seed, "incomplete")
        i = end["info"]
        flags = dict(clean=int(i["arrive_dest"] and not i["crash"] and not i["out_of_road"]),
                     collision=int(i["crash"]), out=int(i["out_of_road"]), timeout=int(end["trunc"]))
        per_seed[seed] = dict(summary, **flags, completion=i["route_completion"],
                              brake_steps=sum(r["u"][0] < 0 for r in lines))
    return per_seed

def aggregate(label, name, seeds):
    data = load(name)
    g = [data[s] for s in seeds]
    sums = {k:sum(r[k] for r in g) for k in ("clean","collision","out","timeout","sqp_fail","steps","brake_steps")}
    return dict(variant=label, seeds=f"{seeds[0]}-{seeds[-1]}", **sums,
                mean_progress=round(mean(r["completion"] for r in g),4), 
                **{str(s):f"{data[s]['result']}@{data[s]['steps']}" for s in seeds})

rows = [aggregate(label, name, range(201,206)) for label,name,_ in groups]
rows += [aggregate(label, name, range(206,209)) for label,_,name in groups if name]
with open('paired.csv','w') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])+["206","207","208"])
    w.writeheader()
    w.writerows(rows)
