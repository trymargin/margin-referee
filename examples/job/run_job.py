"""The command `margin-referee job` runs: each case through the job, then what a person would see.

It looks for every row in what the job produced. It never asks the job how it went.
"""
import json
import sys

import packing

pack = packing.pack_fixed if "--fixed" in sys.argv else packing.pack
read = 0
for line in sys.stdin:
    case = json.loads(line)
    lines, notes = pack(case["output"])
    for i, row in enumerate(case["output"]):
        seen, text = "missing", ""
        for found, word in ((notes, "left out"), (lines, "nothing")):
            hit = next((x for x in found if x["order"] == row["Order"]), None)
            if hit:
                found.remove(hit)   # the same order twice needs two lines
                seen, text = word, hit.get("text", "")
                break
        print(json.dumps({"row": case["row"], "item": i, "seen": seen, "text": text}))
    read += 1
print(json.dumps({"done": read}))
