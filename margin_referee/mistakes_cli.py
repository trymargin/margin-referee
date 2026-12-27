"""The two commands that plant mistakes: ``break`` in a grader, ``job`` in a whole job."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from margin_referee import breaks, job

#: The smallest command `job --run` can use, for a job that takes a list of rows.
RUNNER = '''
a command for --run, to start from (replace your_job; read what it really produced, never ask it):

  import json, sys
  read = 0
  for line in sys.stdin:
      case = json.loads(line)
      sent, told = your_job(case["output"])      # two lists: what went out, and what a person was told
      for i, row in enumerate(case["output"]):
          seen = "missing"
          for found, word in ((told, "left out"), (sent, "nothing")):
              if row["Order"] in found:
                  found.remove(row["Order"])     # the same order twice needs two lines
                  seen = word
                  break
          print(json.dumps({"row": case["row"], "item": i, "seen": seen}))
      read += 1
  print(json.dumps({"done": read}))              # how many cases it read, not how many it finished

"warned" is for a row that went out with a warning on it. Start with one correct input and check that it
comes out clean: if a correct input is flagged, a real warning cannot be told from a false one.'''


def break_(a) -> int:
    """Break answers the grader passes, and rewrite them without changing what they say. 0 every
    change caught and every rewrite passed, 1 at least one slipped past or a rewrite failed, 2 the
    file or the grader could not be used, no saved answer passes as it is, or some broken answers
    came back without a verdict and none slipped past."""
    try:
        rows = breaks.load(pathlib.Path(a.answers).read_text())
        r = breaks.report(rows, a.grader,
                          plant=a.plant, ignore=a.ignore, timeout=a.timeout)
        if a.accepted:
            r["against_accepted"] = breaks.against(r, rows, [
                x.strip() for x in pathlib.Path(a.accepted).read_text(encoding="utf-8-sig").splitlines()
                if x.strip() and not x.startswith("#")])
    except (OSError, ValueError) as e:
        print(f"break: {e}", file=sys.stderr)
        return 2
    print(json.dumps(r, indent=1) if a.json else breaks.plain(r))
    if not r["changes"]:
        return 2
    slipped = r["against_accepted"]["new"] if a.accepted else r["never_noticed"] or r["sometimes_missed"]
    if slipped or any(c["failed"] for c in r["same_answer"]):
        return 1
    return 2 if r["ungraded"] or r["same_answer_ungraded"] else 0


def job_(a) -> int:
    """Put known mistakes through a whole job. 0 nothing new gets through, 1 something does, 2 not
    enough ran to say."""
    try:
        if not 0 < a.timeout < 86400:
            raise ValueError("--timeout must be more than 0 seconds and less than a day")
        if a.only is not None and (a.against or a.accepted or a.proposed):
            raise ValueError("--only replays one case; it takes no --against, --accepted or --proposed")
        last = pathlib.Path(a.against).read_text() if a.against else None
        spec = dict(name=a.name, cases=a.cases, run=a.run, accepted=a.accepted, proposed=a.proposed)
        if a.jobs:
            # a replay may name the file, so that a proposed case can be replayed too
            if a.cases and a.only is None or a.run or a.accepted or a.proposed:
                raise ValueError("with --jobs, the files and the command come from the jobs file")
            listed = job.jobs(pathlib.Path(a.jobs).read_text())
            if a.name is None:
                if a.only is not None:
                    raise ValueError("--only needs the job's name")
                r = job.every(listed, listed=a.jobs, last=last, generate=a.generate, timeout=a.timeout)
                print(json.dumps(r, indent=1) if a.json else job.plain_all(r))
                if not r["exit"] and (left := job.known([j["report"] for j in r["jobs"] if j["report"]])):
                    print(f"job: {left}", file=sys.stderr)
                return r["exit"]
            spec = next((j for j in listed if j["name"] == a.name), None)
            if spec is None:
                raise ValueError(f"the jobs file has no job {a.name!r}")
            spec = {**spec, "cases": a.cases or spec.get("cases")}
            if a.only is not None:
                spec = {k: spec.get(k) for k in ("name", "cases", "run")}
        elif not (a.name and a.cases and a.run):
            raise ValueError("needs a name, a case file and --run, or --jobs")
        r = job.one(spec, last=last, only=a.only, generate=a.generate, timeout=a.timeout, listed=a.jobs)
        print(json.dumps({**r, "exit": job.exit_code(r)}, indent=1) if a.json else job.plain(r))
        if not job.exit_code(r) and (left := job.known([r])):
            print(f"job: {left}", file=sys.stderr)
    except (ValueError, RecursionError) as e:
        print(f"job: could not run, so nothing is known: {e}", file=sys.stderr)
        return 2
    return job.exit_code(r)


def add_commands(sub) -> None:
    bk = sub.add_parser("break", help="can your grader fail? breaks answers it passes, one change "
                        "at a time, and lists the fields it never checks (no model call)",
                        epilog="exit codes: 0 every change was caught, 1 at least one slipped "
                               "past or a right answer written another way failed, 2 nothing "
                               "could be tested")
    bk.add_argument("answers", help='saved answers, JSON lines: {"id", "output", ...}')
    bk.add_argument("--grader", required=True, metavar="CMD",
                    help='your grader as a command: reads the rows on stdin, prints '
                         '{"row": 0, "passed": true} for each')
    bk.add_argument("--plant", action="append", metavar="TEXT",
                    help="for text answers: a sentence that must never pass, such as "
                         "'We have received your payment.' (repeatable)")
    bk.add_argument("--ignore", action="append", metavar="FIELD",
                    help="a field that is allowed to differ, as the report names it, or \"layout\" "
                         "to skip the same answers written another way (repeatable)")
    bk.add_argument("--accepted", metavar="FILE",
                    help="misses you live with, one a line, copied from the report (start with an empty file). A line "
                         "that starts with # is a note: say why. Each line is for one saved answer as it is "
                         "written now, so the same miss in another answer still exits 1")
    bk.add_argument("--timeout", type=float, default=600, metavar="SECONDS")
    bk.add_argument("--json", action="store_true", help="print the whole report as JSON")
    jb = sub.add_parser("job", help="does a mistake reach a person with nothing said? puts correct "
                        "inputs and planted mistakes through your whole job and lists what gets "
                        "through (no model call)",
                        formatter_class=argparse.RawDescriptionHelpFormatter, description=job.__doc__,
                        epilog="exit codes: 0 nothing new gets through, 1 something new does, 2 "
                               "it could not run, or not enough ran to say (never a pass)\n" + RUNNER)
    jb.add_argument("name", nargs="?", help="what you call this job, such as packing")
    jb.add_argument("cases", nargs="?", help="correct inputs and your own planted cases, JSON lines "
                                  "(described above)")
    jb.add_argument("--run", metavar="CMD",
                    help='your job as a command: reads the cases on stdin, prints {"row": 1000, '
                         '"seen": "warned"} for each, then {"done": <cases read>}')
    jb.add_argument("--against", metavar="REPORT.json",
                    help="a report saved earlier with --json: only a miss that is new since then "
                         "exits 1")
    jb.add_argument("--accepted", metavar="FILE",
                    help='misses you live with, JSON lines: {"id", "miss", "reason", "date"}, with '
                         '"miss" copied from the report')
    jb.add_argument("--proposed", metavar="FILE",
                    help="cases somebody suggested and you have not taken: run and reported apart, "
                         "never change the exit code")
    jb.add_argument("--jobs", metavar="FILE",
                    help='every job, JSON lines: {"name", "cases", "run"}, and "accepted" and '
                         '"proposed" if any. Runs all of them, or only NAME')
    jb.add_argument("--generate", type=int, default=20, metavar="N",
                    help="how many cases to make from your correct inputs (default 20, 0 for none). With "
                         "--against, all of last time's run again, and one of any kind it never saw")
    jb.add_argument("--only", metavar="ID", help="replay one case")
    jb.add_argument("--timeout", type=float, default=60, metavar="SECONDS",
                    help="for one job, all of it (default 60)")
    jb.add_argument("--json", action="store_true", help="print the whole report as JSON: with --jobs and no name, one "
                    "report for each job under \"jobs\"; otherwise that job's own report")
