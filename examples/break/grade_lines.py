"""The same grader, reading every field. Money may differ by less than a cent."""
import json
import sys


def same(got, want):
    if isinstance(want, dict):
        return isinstance(got, dict) and all(same(got.get(k), v) for k, v in want.items())
    if isinstance(want, list):
        return (isinstance(got, list) and len(got) == len(want)
                and all(same(g, w) for g, w in zip(got, want)))
    if isinstance(want, float):
        return isinstance(got, (int, float)) and abs(got - want) < 0.01
    return got == want


for line in sys.stdin:
    row = json.loads(line)
    print(json.dumps({"row": row["row"], "passed": same(row["output"], row["expected"])}))
