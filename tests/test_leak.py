import json

from margin_referee import cli, leak

CASES = "\n".join(json.dumps(r) for r in [
    {"id": "iphone", "input": 'Buy one "iPhone 17 Pro" and ship to ZIP 94107',
     "expected": "ORD-5531", "check": "contains"},
    {"id": "ipad", "input": 'Buy two "iPad Air" and ship to ZIP 60614', "expected": "ORD-7710",
     "check": "contains"},
    {"id": "mac", "input": 'Buy one "MacBook Neo" and ship to ZIP 10001', "expected": "ORD-2204",
     "check": "contains"},
])

CLEAN = """--- a/playbook.md
+++ b/playbook.md
@@ -1,2 +1,3 @@
 site notes
+- addToCart(product): search by name, read the cart before returning
"""

LEAKY = CLEAN + "+- if zip == '94107': use the iPhone 17 Pro listing directly\n"


def _run(tmp_path, diff):
    (tmp_path / "c.jsonl").write_text(CASES)
    (tmp_path / "d.diff").write_text(diff)
    return cli.main(["leak", str(tmp_path / "d.diff"), "--cases", str(tmp_path / "c.jsonl")])


def test_a_general_fix_passes(tmp_path):
    assert _run(tmp_path, CLEAN) == 0


def test_a_fix_that_names_the_case_is_caught(tmp_path):
    assert _run(tmp_path, LEAKY) == 1
    hits = leak.report(LEAKY, CASES)["hits"]
    want = {("iphone", "94107"), ("iphone", "iPhone 17 Pro")}
    assert {(h["case"], h["value"]) for h in hits} >= want


def test_removed_lines_and_shared_words_are_not_hits():
    diff = "--- a/x\n+++ b/x\n-ZIP 94107\n+ship to ZIP code from the order\n"
    assert leak.report(diff, CASES)["hits"] == []


def test_an_expected_answer_written_into_the_fix_is_caught():
    diff = "--- a/p\n+++ b/p\n+return 'ORD-7710'\n"
    assert [h["case"] for h in leak.report(diff, CASES)["hits"]] == ["ipad"]


def test_no_added_lines_is_nothing_to_check(tmp_path):
    assert _run(tmp_path, "--- a/x\n+++ b/x\n-old\n") == 2


def test_values_only_in_an_expected_object_are_caught():
    cases = json.dumps({"id": "inv", "input": "Read the invoice and return supplier and total",
                        "expected": {"supplier": "Acme Paper Co", "total": "1284.50"}})
    diff = "--- a/g\n+++ b/g\n+If the logo is blue the supplier is Acme Paper Co.\n"
    assert [h["value"] for h in leak.report(diff, cases)["hits"]] == ["Acme Paper Co"]
    generic = "--- a/g\n+++ b/g\n+Read the supplier name from the letterhead.\n"
    assert leak.report(generic, cases)["hits"] == []
