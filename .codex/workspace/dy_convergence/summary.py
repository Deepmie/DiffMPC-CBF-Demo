"""Produce the numerical tables from logs without re-running MetaDrive."""

import ast, json
from collections import Counter
from pathlib import Path
from statistics import mean, median


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def show(mode, rs):
    counts = Counter(r["status"] for r in rs)
    calls = [r["calls"] for r in rs]
    strict = sum(max(r["returned"]) < 0.001 for r in rs if "returned" in r)
    print(
        mode,
        len(rs),
        dict(counts),
        "calls mean/median",
        round(mean(calls), 2),
        median(calls),
        "returned OK",
        strict if "returned" in rs[0] or any("returned" in r for r in rs) else "n/a",
    )


root = Path("results")
for path in sorted(root.glob("*.jsonl")):
    show(path.stem, rows(path))
for name in ["trained", "warm"]:
    rs = rows(root / f"{name}.ndjson")
    for mode in sorted(set(r["mode"] for r in rs)):
        show(name + " " + mode, [r for r in rs if r["mode"] == mode])
for path in sorted(root.glob("verify*.ndjson")):
    rs = rows(path)
    ok = [r for r in rs if r["code"] == 1]
    print(
        path.stem,
        len(rs),
        len(ok),
        sum(max(r["returned"]) < 1.0e-3 for r in ok),
        "max per criterion",
        *[round(max(row), 9) for row in zip(*[r["returned"] for r in ok])],
        "restarts",
        sum(r.get("restarted", False) for r in rs),
        "mean calls",
        round(mean(r["calls"] for r in rs), 2),
    )
for mode in ["base", "checked", "final", "active"]:
    total = good = 0
    rates = []
    for seed in range(203, 208):
        lines = (root / f"{mode}{seed}.txt").read_text().splitlines()
        data = [v.split() for v in lines if v[0].isdigit()]
        outcome = ast.literal_eval(lines[-1]) if lines[-1].startswith("{") else None
        status = Counter(v[7] for v in data)
        total += len(data)
        good += status["CONVERGED"]
        rates.append(status["CONVERGED"] / len(data))
        print(
            mode,
            seed,
            len(data),
            dict(status),
            round(100 * rates[-1], 3),
            "% progress",
            data[-1][6],
            "calls",
            round(mean(int(v[8]) for v in data), 2),
            "seconds",
            data[-1][-1],
            outcome,
        )
    print(
        mode,
        good,
        total,
        "pooled",
        round(100 * good / total, 3),
        "per seed",
        round(100 * mean(rates), 3),
    )
