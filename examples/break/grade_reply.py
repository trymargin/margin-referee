"""A reply passes when it mentions the right facts and signs off."""
import json
import sys

for line in sys.stdin:
    row = json.loads(line)
    text = row["output"]
    ok = "Thank you" in text and all(m in text for m in row["expected"]["must_mention"])
    print(json.dumps({"row": row["row"], "passed": ok}))
