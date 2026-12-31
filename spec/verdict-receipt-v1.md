# Verdict receipt v1

A verdict receipt records one decision about one AI change: was the candidate setup (a model,
prompt, tool or host) as good as the baseline on the same cases, and at what cost. Anyone can
check it without trusting the tool that produced it.

## Format

- **Envelope:** DSSE (`payloadType: application/vnd.in-toto+json`), with the signature computed over
  the DSSE pre-authentication encoding `DSSEv1 <len(type)> <type> <len(payload)> <payload>`.
- **Payload:** an in-toto Statement v1 with `predicateType: https://trymargin.io/verdict-receipt/v1`.
  The JSON Schema for the statement is `verdict-receipt-v1.schema.json` in this directory.
- **Subjects:** the sha256 of each side's setup string, named `baseline` and `candidate`.
- **Signature:** Ed25519. A receipt Margin issues names its key by `keyid`, the sha256 of the raw
  public key. The public key is served at `https://trymargin.io/.well-known/margin-receipt-key`.
- **Unsigned receipts** have an empty `signatures` list. `margin-referee replay|check|hurdle|ontology-sql
  --receipt out.json` writes one with `assuranceLevel: self-run`. It is your own record, and its
  format is the same.

## Predicate fields

| field | meaning |
|---|---|
| `decision` | `ship`, `ship_if_worth_the_cost`, `do_not_ship` or `not_enough_evidence` |
| `why` | the reason in one sentence |
| `decisionRule` | the metric, the bar (0.97 of the baseline's pass rate, a relative bar), the one-sided 95% bound it is shown by, and how that confidence rises with each candidate tried while the bar stays fixed. When the team set its own bar (`--max-drop`), `bar` is null, `maxDropPoints` is the largest drop allowed in pass-rate points, `setBy` is `--max-drop`, and `direction` says so: a loose bar is visible to whoever verifies the receipt |
| `paired` | cases compared on both sides, cases won and lost, pass counts, the quality gap (estimate, worst case at the gate's confidence, and what the bar allows), and the cases left out: `unanswered`, `unansweredReasons`, and `stopped` when the run was cut short |
| `boundBasis` | what the bound was taken over, in words: `bound over 120 cases`, or, when the cases declared groups (repeats or siblings that are not independent), `bound over 30 groups (120 cases)`. Null when no case was paired |
| `candidatesTried` | how many tries were made on these cases: each setup tried, and each earlier run of the same setup that could have passed. The bar is corrected for it. It counts only the tries the tool saw |
| `costPerCase` | each side's mean cost per case, or null when no cost was logged |
| `scoring` | both halves of the bill. `graded` answers, `gradedBy` (`codeCheck` / `modelJudge`) saying which grader produced each score, `samplingRate` (the share an LLM judge scored), `applicationSpendUsd` (what the models cost), `scorerSpendUsd` (what grading cost) and `scorerShare` (grading's share of the two together). ⛔ A number that was not recorded is null, never 0: "grading cost nothing" and "grading spend was not measured" are different claims. Absent on a receipt written before this field existed |
| `segments` | per labelled segment: cases, lost, won, and whether it is proven worse or, for a release-critical segment, proven to hold. With by_rate true, lost and won count cases that pass less or more often over their tries, not whole cases |
| `worseCases` | the first cases the candidate got wrong that passed before, or that pass less often now when everyTry decided |
| `tunedOn` | present only when the team marked cases the change was tuned on: how many (`cases`), how the pass rate moved on them (`changePoints`), how many it never saw (`neverSawCases`), and which set decided (`decidedBy`). When the unseen cases decided, `paired` counts only those |
| `everyTry` | present only when a case was tried more than once: for each side, how often a case passes over its tries, averaged over the cases; how many cases pass less often and more often than before; how many tries had no answer (left out of both rates; a holds must be true even if they had gone against the candidate, a worse even if they had gone its way); and decided, whether this reading gave the verdict. When it did, lost, won, the quality gap and worseCases speak of cases passing less or more often, while the passed counts still take a case as passed only when every try passed: `{baselinePassRate, candidatePassRate, casesPassingLessOften, casesPassingMoreOften, triesWithoutAnswer, decided}` |
| `releaseRules` | the release rules declared before the comparison: the SHA-256 of their canonical JSON, each rule's name and type, the rules that vetoed, and how many cases could not be checked; null when none were declared |
| `rerunVariance` | present only when the verdict was taken over repeated runs: `included` (the bound adds the variance between re-runs of each side), `runsPerSide`, and `sdPoints` (the standard deviation of one run's gap from reruns, in points). Absent means the bound counts case-to-case variation only |
| `notCovered` | present only when Margin meters the project and the verdict's cases left some of its metered steps out: `steps` (the step names) and `note`. The verdict says nothing about these steps. Absent on a self-run receipt, where no meter is read |
| `answeredByAnotherModel` | present only when a reply named a model other than the one asked for: per side, each such model and how many replies named it |
| `requestAdjustments` | present only when a side's requests differ from the usual ones (temperature 0, max_tokens): per side, what differs, such as `no temperature`, `reasoning off for tool calls` or `reasoning effort asked for, not confirmed`. The two sides may then not have been sent the same settings |
| `independence` | who ran the check (`ranBy`), who paid (`paidBy`), whose cases and grader it used (`casesAndGraderFrom`), who saw the result before anyone else (`sawTheResultFirst`) and what nobody can tell from the receipt (`notKnown`). The same for every receipt of one `assuranceLevel`, except `casesAndGraderFrom`, which names who supplied each when whoever ran the check stated it; null when the level is unknown |
| `refereeVersion` | the version of `margin-referee` that wrote the receipt |
| `questions` | present only when the source let the questions be compared: cases on both sides, how many had a question to compare, and how many changed between the runs. A changed case is unanswered |
| `flaggedRuns` | present only when the team flagged runs as cheating or suspect: how many, and the decision with them as scored, counted as failed, and left out. The verdict ships only when all three do |
| `casesDigest` | a digest of the case set when known, else null |
| `assuranceLevel` | `run-by-margin` (Margin replayed the cases), `scored-by-customer` (Margin judged two experiments the team ran), `self-run`, or `unknown` |
| `nonClaims` | what the receipt does not establish, inside the signed bytes |

## What a receipt is not

A valid signature shows who issued the receipt and that nobody edited it since. It does not show
that the grader was fit for purpose, that the cases cover production, or that a person decided to
ship. It is not a certification or an attestation of compliance. A team's reported outcome after
shipping is kept out of the receipt on purpose: a receipt is never edited.

## Verify

    pip install "margin-referee[verify]"
    margin-referee verify receipt.json --key-url https://trymargin.io/.well-known/margin-receipt-key

This spec is open. Anyone may write or check receipts in this format. It is published at
https://trymargin.io/verdict-receipt/v1, the address every receipt names as its `predicateType`,
and the schema at https://trymargin.io/verdict-receipt/v1/schema.json.
