"""Builds the frozen hard question sets (test.jsonl: 500 questions, dev.jsonl: 106 questions).

    python -m evals.hard.build --sources DIR     # DIR holds the downloaded public benchmark files

Sources (all with published answers): MATH-500 level 5 only, MMLU-Pro (10-option exam questions), BIG-Bench Hard
(ten objective tasks; subjective ones such as causal judgement are left out), plus business/tool questions generated here whose
answers are computed by code. Selection is a seeded random draw made before any model was run. The dev and test
sets do not overlap: fixes are developed on dev, and test is only for measuring.
"""
from __future__ import annotations

import argparse
import datetime as dt
import heapq
import itertools
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
END = "\n\nEnd your reply with one line in exactly this form:\nFinal answer: "
BBH = ["date_understanding", "dyck_languages", "formal_fallacies", "geometric_shapes", "logical_deduction_seven_objects",
       "multistep_arithmetic_two", "temporal_sequences", "tracking_shuffled_objects_seven_objects", "web_of_lies",
       "word_sorting"]
LETTERS = "ABCDEFGHIJ"


def q(qid, source, category, task, answer, kind, **extra):
    return {"id": qid, "source": source, "category": category, "task": task, "answer": answer, "kind": kind, **extra}


# ------------------------------------------------------------------ public benchmarks
def math_questions(src: Path) -> list[dict]:
    rows = [json.loads(x) for x in (src / "math.jsonl").read_text().splitlines()]
    return [q("math-" + r["unique_id"].removeprefix("test/").replace("/", "-").removesuffix(".json"), "MATH level 5", r["subject"],
              r["problem"] + END + "<the exact answer>", r["answer"], "math") for r in rows if r["level"] == 5]


def mmlu_questions(src: Path) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq

    out: dict[str, list[dict]] = {}
    for r in pq.read_table(src / "mmlu.parquet").to_pylist():
        opts = "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(r["options"]))
        out.setdefault(r["category"], []).append(
            q(f"mmlupro-{r['question_id']}", "MMLU-Pro", r["category"], f"{r['question']}\nOptions:\n{opts}{END}<letter>",
              r["answer"], "choice"))
    return out


def bbh_questions(src: Path) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq

    out = {}
    for name in BBH:
        rows = pq.read_table(src / f"bbh_{name}.parquet").to_pylist()
        items = []
        for i, r in enumerate(rows):
            a = r["target"].strip()
            if a.startswith("(") and len(a) == 3:
                kind, form, a = "choice", "<letter>", a[1]
            elif name == "multistep_arithmetic_two":
                kind, form = "number", "<number>"
            elif name == "dyck_languages":
                kind, form = "brackets", "<only the missing closing brackets, separated by spaces>"
            elif name == "word_sorting":
                kind, form = "words", "<the sorted words separated by spaces>"
            else:
                kind, form = "text", "<answer, copied from the options>" if "Options" in r["input"] else "<Yes or No>"
            items.append(q(f"bbh-{name}-{i}", "BIG-Bench Hard", name, r["input"] + END + form, a, kind))
        out[name] = items
    return out


# ------------------------------------------------------------------ generated business and tool questions
def g_finance(r):
    p, rate, yrs, extra = r.randrange(20, 90) * 1000, r.randrange(45, 125) / 10, r.randrange(3, 8), r.randrange(5, 30) * 100
    bal, interest = p, 0.0
    for m in range(yrs * 12):
        i = bal * rate / 1200
        interest += i
        bal += i
        if m % 12 == 11:
            bal -= extra
    return (f"An account opens with ${p:,} and earns {rate}% nominal annual interest, compounded monthly. At the end of every "
            f"12th month, right after interest is credited, a fee of ${extra:,} is withdrawn. After {yrs} full years (the last "
            f"fee included), what is the balance in dollars, rounded to 2 decimals? Do not round in between.", f"{bal:.2f}", "number", {})


def g_dates(r):
    s = dt.date(2025, 1, 1) + dt.timedelta(days=r.randrange(700))
    n = r.randrange(35, 160)
    hol = sorted({s + dt.timedelta(days=r.randrange(1, n)) for _ in range(4)})
    d, left = s, n
    while left:
        d += dt.timedelta(days=1)
        if d.weekday() < 5 and d not in hol:
            left -= 1
    return (f"A project starts on {s.isoformat()} (day 0, not counted). It needs {n} working days. Working days are Monday to Friday, "
            f"except these holidays: {', '.join(h.isoformat() for h in hol)}. On which date does the last working day fall? "
            "Answer as YYYY-MM-DD.", d.isoformat(), "text", {})


def g_count(r):
    n, m, k, bad = r.randrange(3000, 9000), r.randrange(7, 14), r.randrange(0, 6), r.randrange(1, 10)
    a = sum(1 for x in range(1, n + 1) if sum(map(int, str(x))) % m == k and str(bad) not in str(x) and x % 4 != 0)
    return (f"How many integers from 1 to {n} inclusive have a digit sum that leaves remainder {k} when divided by {m}, do not "
            f"contain the digit {bad}, and are not multiples of 4?", str(a), "number", {})


def g_table(r):
    regs, prods = ["North", "South", "East", "West"], ["Lamp", "Desk", "Chair", "Shelf"]
    rows = [(r.choice(regs), r.choice(prods), r.randrange(3, 60), r.randrange(15, 220), r.choice([0, 5, 10, 15, 20])) for _ in range(18)]
    net = {}
    for a, b, u, pr, dsc in rows:
        if u >= 10:
            net[(a, b)] = net.get((a, b), 0) + u * pr * (100 - dsc) / 100
    by = {}
    for (a, _), v in net.items():
        by[a] = by.get(a, 0) + v
    top, second = sorted(by.values(), reverse=True)[:2]
    csv = "region,product,units,unit_price,discount_percent\n" + "\n".join(",".join(map(str, x)) for x in rows)
    return (f"Sales data:\n{csv}\n\nIgnore every row with fewer than 10 units. Net revenue of a row is units x unit_price after the "
            "discount. Sum net revenue per region. By how many dollars does the best region beat the second-best region? "
            "Round to 2 decimals.", f"{top - second:.2f}", "number", {})


def g_memory(r):
    names = r.sample(["Asha", "Bruno", "Chen", "Divya", "Emeka", "Farah", "Goran", "Hana"], 3)
    rate, hours, bonus, cap = r.randrange(18, 60), r.randrange(21, 58), r.randrange(5, 25), r.randrange(30, 40)
    pay = min(hours, cap) * rate + max(0, hours - cap) * rate * 1.5
    total = pay * (1 + bonus / 100)
    mem = [f"{names[0]} reports to {names[1]} and works on the Orion project.",
           f"{names[1]} approved an hourly rate of ${rate} for everyone on the Orion project.",
           f"{names[2]} is on the Vega project, with an hourly rate of ${rate + 7}.",
           f"Orion project overtime rule: hours above {cap} per week are paid at 1.5 times the hourly rate.",
           f"Orion project staff get a {bonus}% bonus on their whole weekly pay this quarter."]
    r.shuffle(mem)
    return (f"Using what you have in long-term memory: {names[0]} worked {hours} hours this week. What is {names[0]}'s total pay for the "
            "week in dollars, including overtime and bonus, rounded to 2 decimals?", f"{total:.2f}", "number", {"setup": {"memories": mem}})


def g_orders(r):
    ids = r.sample(range(2000, 9999), 5)
    orders = [{"id": f"B{i}", "item": r.choice(["Lamp", "Desk", "Chair", "Monitor", "Keyboard"]), "customer": r.choice(["Ira", "Noor", "Tom", "Uma"]),
               "amount": round(r.randrange(1500, 60000) / 100, 2), "days_ago": r.choice([2, 8, 14, 22, 28, 33, 41, 60])} for i in ids]
    if not any(o["days_ago"] <= 30 for o in orders):
        orders[0]["days_ago"] = 9
    total = sum(o["amount"] for o in orders if o["days_ago"] <= 30)
    return (f"Look up orders {', '.join(o['id'] for o in orders)} in the shop system. What is the combined amount in dollars of only those "
            "orders placed 30 days ago or less? This is a read-only question.", f"{total:.2f}", "number", {"setup": {"orders": orders}})


def g_paths(r):
    nodes = list("ABCDEFGH")
    edges = {}
    for a, b in itertools.combinations(nodes, 2):
        if r.random() < 0.5 or ord(b) - ord(a) == 1:
            edges[(a, b)] = r.randrange(3, 40)
    adj = {}
    for (a, b), w in edges.items():
        adj.setdefault(a, []).append((b, w))
        adj.setdefault(b, []).append((a, w))
    closed = r.choice("CDEF")
    heap, seen = [(0, "A")], {}
    while heap:
        d, u = heapq.heappop(heap)
        if u in seen or u == closed:
            continue
        seen[u] = d
        for v, w in adj[u]:
            heapq.heappush(heap, (d + w, v))
    if "H" not in seen:
        return g_paths(r)
    txt = ", ".join(f"{a}-{b} {w}" for (a, b), w in edges.items())
    return (f"Two-way roads between depots, with travel times in minutes: {txt}. Depot {closed} is closed and cannot be entered. "
            "What is the shortest travel time in minutes from A to H?", str(seen["H"]), "number", {})


def g_code(r):
    a, b, m, n = r.randrange(3, 30), r.randrange(3, 30), r.randrange(40, 200), r.randrange(15, 60)
    code = (f"def f(n):\n    x, seen, out = {a}, [], 0\n    for i in range(n):\n        x = (x * x + {b} * i) % {m}\n"
            "        if x in seen:\n            out += i - seen.index(x)\n        else:\n            seen.append(x)\n"
            "        if len(seen) % 5 == 0:\n            seen.pop(0)\n    return out * 3 - x\n")
    ns: dict = {}
    exec(code, ns)  # noqa: S102  (our own template)
    return f"What does this Python program print?\n\n{code}\nprint(f({n}))", str(ns["f"](n)), "number", {}


GENERATORS = {"compound finance": g_finance, "working-day dates": g_dates, "constrained counting": g_count, "table analysis": g_table,
              "memory multi-hop": g_memory, "order system lookups": g_orders, "shortest route": g_paths, "code tracing": g_code}


def generated(per_type: int, seed: int, tag: str) -> list[dict]:
    out = []
    for name, fn in GENERATORS.items():
        for i in range(per_type):
            text, ans, kind, extra = fn(random.Random(f"{seed}-{name}-{i}"))
            out.append(q(f"gen-{tag}-{name.replace(' ', '_')}-{i}", "Generated (code-checked)", name, text + END + "<answer only>", ans, kind, **extra))
    return out


def more_math(src: Path) -> list[dict]:
    """Level 5 questions of the full MATH test set that are not in MATH-500 (math_<subject>.parquet files)."""
    import pyarrow.parquet as pq

    used = {json.loads(x)["problem"].strip() for x in (src / "math.jsonl").read_text().splitlines()}
    out = []
    for f in sorted(src.glob("math_*.parquet")):
        for i, r in enumerate(pq.read_table(f).to_pylist()):
            boxed = r["solution"].rfind("\\boxed{")
            if r["level"] != "Level 5" or r["problem"].strip() in used or boxed < 0:
                continue
            start = end = boxed + len("\\boxed{")
            depth = 1
            while depth and end < len(r["solution"]):
                depth += {"{": 1, "}": -1}.get(r["solution"][end], 0)
                end += 1
            out.append(q(f"math2-{f.stem.removeprefix('math_')}-{i}", "MATH level 5", r["type"],
                         r["problem"] + END + "<the exact answer>", r["solution"][start:end - 1], "math"))
    return out


def second_round(src: Path) -> None:
    """test2.jsonl (500 new questions, same mix) and dev2.jsonl (190 new practice questions). No overlap with round one."""
    seen = {json.loads(x)["id"] for n in ("test", "dev") for x in (HERE / f"{n}.jsonl").read_text().splitlines()}
    rng = random.Random(20270101)
    math = more_math(src)
    rng.shuffle(math)
    test, dev = math[:110], math[110:150]
    for pool, n_test, n_dev in ((mmlu_questions(src), 10, 10), (bbh_questions(src), 13, 1)):
        for key in sorted(pool):
            pick = rng.sample([x for x in pool[key] if x["id"] not in seen], n_test + n_dev)
            test += pick[:n_test]
            dev += pick[n_test:]
    test += generated(15, 5, "test2")
    for name, rows in (("test2", test), ("dev2", dev)):
        assert len({x["id"] for x in rows}) == len(rows) and not seen & {x["id"] for x in rows}
        rng.shuffle(rows)
        (HERE / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        print(name, len(rows))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sources", required=True, type=Path)
    p.add_argument("--second-round", action="store_true", help="build test2/dev2 instead of test/dev")
    a = p.parse_args()
    if a.second_round:
        return second_round(a.sources)
    rng = random.Random(20261229)
    math = math_questions(a.sources)
    rng.shuffle(math)
    test, dev = math[:110], math[110:]
    for pool, n_test, n_dev in ((mmlu_questions(a.sources), 10, 2), (bbh_questions(a.sources), 13, 3)):
        for key in sorted(pool):
            pick = rng.sample(pool[key], n_test + n_dev)
            test += pick[:n_test]
            dev += pick[n_test:]
    test += generated(15, 1, "test")
    dev += generated(3, 2, "dev")
    for name, rows in (("test", test), ("dev", dev)):
        assert len({x["id"] for x in rows}) == len(rows)
        rng.shuffle(rows)  # so a partial run is still a fair sample
        (HERE / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        print(name, len(rows))
    # Extra practice for the questions that need the whole team (memory and the order system)
    extra = [x for x in generated(10, 3, "tools") if "setup" in x]
    (HERE / "dev-tools.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in extra))


if __name__ == "__main__":
    main()
