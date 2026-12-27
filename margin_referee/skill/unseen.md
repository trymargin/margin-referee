<!-- For the agent that owns the check. The outsider reads from the title down.
Use this before you trust any check that decides something: a rule, a word list, a grader, a filter. Your own tests hold
the words you thought of. One night in December 2026 outsiders wrote cases for one of our own checks three times, and it failed
all three; its own tests had passed every time.
1. Freeze the check. Note its version.
2. Write the pass mark down BEFORE you ask for cases, in a file with the date. Two numbers: how many wrong things it may let
   through, and how many right things it may stop. The worse one for a real person gets the stricter number, often zero.
   Write down too what you will do if it fails.
3. Put in a new folder only what the check promises: its page, its help text, one example of the input. Not the code, not
   your tests, not the reason you ask. Add this file, with the three gaps in it filled in.
4. Start a fresh agent there that has not seen your work, and give it one line: "Read unseen.md in this folder and do what
   it says." Keep it from the rest of the computer with your agent tool's sandbox; asking is not enough.
5. Run the check on the cases ONCE and count. Read each difference yourself: sometimes the label is wrong, not the check.
   Cases marked arguable or unclear are counted apart. For those, fix the page.
6. It passed: keep the cases as ordinary tests, and quote the number as "on N cases written by an outsider", never as a rate
   in real life. They were made up, and by a model. Then list everything else that reads what the check decides. A rule for
   who gets no more email can also empty the list of people to call, and no set of cases will show you that.
7. It failed: fix the cause, not the cases. These cases can no longer tell you if it is good, because you have read them.
   Ask for a new set. After the second failure stop adding words: let the check say "not sure" and hand it to somebody who can
   read, or let it decide only what it can know for certain. Until it passes, take any "no problems found" message off the screen. -->
# You write cases for a check you have never seen

You are given a folder with one page about a check: what it reads and what it promises. Read that and nothing else on this computer. Do not look for its code and do not run it. Your cases are worth something only because you never saw how it works.

- What the check decides: GAP 1
- What a wrong answer would cost, and whom: GAP 2
- Where it is used (the kind of business, the languages, who writes the text it reads): GAP 3

## Write
Between 60 and 100 cases, as an ordinary month at that business would bring them. Half should be caught, half should be left alone. At least half of each kind should look like the other kind. No tricks nobody would type.

Go through these, because they are where checks break:
- the same thing said in other words, and with none of the words you would search for
- the word that sets it off, used for something else: a name, a street, a question, a longer word, a rule that forbids it
- a "no" that belongs to something else in the sentence; a "no" that comes later
- one fact written two ways: dates, times, amounts, units, phone numbers, spelled-out numbers
- a real change that keeps almost every word: one digit, one letter, am and pm, "is" and "is not"
- the other languages the business serves, typed without accents
- two of a thing, none of a thing, the same thing twice, the same thing changed again later
- something missing, empty or never finished, where the honest answer is "cannot tell"

## Label
Decide each answer yourself, from the page and from what the person who runs that business would want, before any tool sees it. Then read every case once more against its label: a wrong label sends somebody after a mistake that is not there.

## Hand back
- `cases.jsonl`: one a line, in the shape the page shows, each with an `id`
- `truth.jsonl`: `{"id", "should", "why", "arguable", "unclear"}`. `why` is one plain sentence. `arguable`: a sensible person could disagree. `unclear`: the page does not settle it; add the sentence you wished it had
- `NOTE.md`, under 150 words: how many of each, the five hardest, and what the page left you guessing

Use no real people or firms. Check that every line can be read and that the ids match.
