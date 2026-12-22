"""A grader of the kind many teams write first. It passes every bill in answers.jsonl."""
import json
import sys

for line in sys.stdin:
    row = json.loads(line)
    got, want = row["output"], row["expected"]
    ok = (str(got["supplier"]).lower() == want["supplier"].lower()
          and got["invoice_number"] == want["invoice_number"]
          and got["invoice_date"] == want["invoice_date"]
          and abs((got["total"] or 0) - want["total"]) < 0.01
          and len(got["lines"]) == len(want["lines"]))
    print(json.dumps({"row": row["row"], "passed": ok}))
