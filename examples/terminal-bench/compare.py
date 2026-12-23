"""Which Terminal-Bench 4.1 ranks can be told apart? Standard library only.

    python3 compare.py

top15.json holds the board's top 15 on 2026-12-22: for each entry, how many of its 5 runs passed on
each of the 66 tasks. Two entries are compared task by task, at 95%, in two ways:
  tasks   would the gap hold on other tasks like these? (spread of the gap across the 66 tasks)
  reruns  would it hold if the same 66 tasks were run again? (spread across the 5 runs of a task)
"""
import json
import math
import statistics as st
from pathlib import Path

T95, T95_OF_14 = 1.997, 3.024  # 65 degrees of freedom; the second allows for 14 comparisons
DATA = json.loads((Path(__file__).parent / "top15.json").read_text())
ROWS = [(name, score, [int(x) / 5 for x in runs]) for name, _, score, runs in DATA["rows"]]


def gap(a, b, t=T95):
    """(gap, plus or minus over tasks, plus or minus over reruns), in points."""
    d = [x - y for x, y in zip(a, b)]
    rerun = math.sqrt(sum((p * (1 - p) + q * (1 - q)) / 4 for p, q in zip(a, b))) / len(d)
    return 100 * st.mean(d), 100 * t * st.stdev(d) / math.sqrt(len(d)), 196 * rerun


if __name__ == "__main__":
    for title, pairs in (("each entry and the one below it", zip(ROWS, ROWS[1:])),
                         ("first place and each other entry", ((ROWS[0], r) for r in ROWS[1:]))):
        print(title)
        for a, b in pairs:
            g, tasks, reruns = gap(a[2], b[2])
            print(f"  {a[0]:25s} {b[0]:25s} {g:5.1f}  tasks +/-{tasks:4.1f} "
                  f"{'apart' if g > tasks else 'too close':9s}  reruns +/-{reruns:3.1f} "
                  f"{'apart' if g > reruns else 'too close'}")
