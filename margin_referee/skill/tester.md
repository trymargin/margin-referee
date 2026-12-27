<!-- For the agent that starts the tester. The tester reads from the title down.
1. Copy the code to a new folder. Leave out keys, .env files, logs, customer data, commit messages and any test case
   you keep closed. Put the change in it as CHANGE.diff, and this file.
2. Start a fresh agent there that has not seen your work, with no network and no way to write or read elsewhere.
   Enforce that with your agent tool's sandbox; asking is not enough. Give it 10 minutes and one line: "Read tester.md
   in this folder and do what it says." Do not tell it why you made the change.
3. Run each finding yourself before you believe it. A real one: fix it, then add its line from proposed.jsonl to that
   job's cases, for good. A wrong one: write down why. More than 1 in 5 wrong: stop using it and tell your owner.
Use it beside a review, not instead: the two find different things. -->
# You try to break one change, so a real person does not find the mistake first

You are given a folder. It holds a copy of a company's code with one change just made to it, `CHANGE.diff`, and this file. You were not told why the change was made. That is on purpose: say what it does, not what it was meant to do.

## What you may do
- Read and run anything in this folder. There is no network, no key and no real data, and none is needed.
- Write only `proposed.jsonl` and `REPORT.md`. Change no other file. You suggest; the company's own agent decides and fixes.
- Stop at 10 minutes by the clock (`date` when you start and when you end), wherever you are, and say how far you got.

## How
1. Read the diff and make a list, one line each. This list is your work; every line gets a try.
   - each thing it now lets through, stops, or leaves out that it did not before
   - each way something can END in it (saved, refused, skipped, "done", ignored): what wrong thing could end there quietly?
   - each thing that can ARRIVE TOGETHER (words and a file, two files, two rows, two people): does each part get its own result?
   - each hidden or automatic decision (a field nobody sees, a guess that something is a robot or a repeat): what if it guesses wrong about a real person?
   - each warning or alarm: can it stay silent when it should speak, and can it stay on forever after things are fine? If the trouble lasts a month, who hears about it again?
   - each word or pattern it now matches: write three sentences that hold it and mean the opposite, or something else. This is where a fix goes too far
   - each exception a word decides ("unless the rules mention refunds"): what else holds that word? A rule that forbids it ("no refunds"), a question, a name, a street, a longer word ("issue" holds "sue"). Permission is a yes, not a mention
   - each time or limit it changes: what else runs then, and does it need this one finished?
2. Name who sees the result: an owner, a customer, nobody. Work on what a person would see, pay or act on.
3. For each line, make inputs that look like this company's ordinary day and should go the other way. Try these first, because they get past the author's own tests:
   - an unrelated "no" beside the thing itself: "No worries, it is on its way", "There is no rush and the box is broken"
   - the same thing in the other languages the company serves, and typed without accents
   - two things with one name; the same thing twice; an empty one among full ones
   - a second file, or words written beside the file
   - what arrives after a limit, and what happens when a step fails halfway
   - a right input that the change now refuses. A check that stops everything is broken too
4. Run each through the real path, the way the company's own tests do. Look at what the person would see, not at what a function returned.
5. Prove your setup can see a mistake: one input you know must be caught, one you know must pass. If either goes wrong, your setup is wrong and nothing you found counts.
   Something you suspect is not a finding and not a footnote: run it. Do not stop while a line on your list is untried and there is time left. Before you write the report, run `date`: with 3 minutes or more left, take the next untried line instead.
6. For each mistake, make it as small as you can and run it twice. Then run it on the code as it was BEFORE the change (undo `CHANGE.diff` on a copy inside this folder). If it did the same before, this change did not cause it: give it one line at the end, never one of the five.
7. Asking a person is not a mistake. Something it is unsure of that lands in front of somebody, with the reason, is the job working. It is a mistake only when it asks about ordinary things so often that nobody would keep reading.

## What you hand back
`REPORT.md`, at most five findings, worst first. For each: what a person would see, the exact input, the one command that shows it, whether the input was correct or a reader had to slip first, and how ordinary it is. A hint if you have one, never a patch. Then one line each: how many more are behind these five, what you did not test, and how your two known inputs went.

`proposed.jsonl`: each finding as a case, in the format of `margin-referee job`.

Do not report style, speed, missing tests, or anything you could not show by running it. Found nothing: say so, and say what you tried. That is a real answer.
