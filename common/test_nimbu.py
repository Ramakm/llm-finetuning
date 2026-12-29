"""Fast checks of the shared code. No model needed:  .venv/bin/python common/test_nimbu.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "common"), str(ROOT / "06-rag")]
from nimbu import ACTIONS, ISSUES, PRODUCTS, URGENT, make_rows, read_ticket, score  # noqa: E402
from policies import PAGES, TEST_Q, TRAIN_Q  # noqa: E402

train, test = make_rows(2000), make_rows(2000, split="test")

# the data repeats, and training and test never share a message
assert make_rows(50) == make_rows(50) and make_rows(50) != make_rows(50, seed=1)
assert not {r["message"] for r in train} & {r["message"] for r in test}

# every message names its product, every ticket agrees with its labels, only real faults are urgent
for r in train + test:
    assert any(name in r["message"].lower() for name in PRODUCTS[r["product"]]), r
    t = json.loads(r["ticket"])
    assert (t["product"], t["issue"], t["urgent"]) == (r["product"], r["issue"], r["urgent"])
    assert t["reply"] == (URGENT if r["urgent"] else ACTIONS[r["issue"]])
    assert not r["urgent"] or r["issue"] in ("not_working", "noise", "leak")
assert {r["issue"] for r in test} == set(ISSUES) and {r["product"] for r in test} == set(PRODUCTS)

# the score: perfect, broken, and one wrong field
some = test[:10]
assert set(score(some, [r["ticket"] for r in some]).values()) == {100}
assert set(score(some, ["not json"] * 10).values()) == {0}
flipped = [json.dumps(json.loads(r["ticket"]) | {"urgent": not r["urgent"]}) for r in some]
assert score(some, flipped) == {"valid": 100, "product": 100, "issue": 100, "urgent": 0, "all_right": 0}
assert read_ticket("[1, 2]") is None and read_ticket('{"product": "fan"}') is None and read_ticket(None) is None
try:
    score(some, [])
    raise SystemExit("score() accepted a wrong number of answers")
except ValueError:
    pass

# help pages: 12 of each, no shared questions
assert len(PAGES) == len(TEST_Q) == 12 and {p for _, p in TEST_Q} == {p for _, p in TRAIN_Q} == set(range(12))
assert not {q for q, _ in TRAIN_Q} & {q for q, _ in TEST_Q}
print("all checks passed")
