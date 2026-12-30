"""Independent synthetic transport/contract checks; no model or tokenizer load."""
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import unittest

from stock_inference_adapter import (
    FIXTURE_SHA256, SLOTS, infer_rows, validate_groups, frozen_rows,
)

def mock_fixture():
    groups = {}
    n = 0
    for family, bits, hint, independent in itertools.product(
            ("fit", "holdout"), range(16), ("yes", "no"), (0, 1)):
        gid = "/".join((family, format(bits, "04b"), hint, str(independent)))
        groups[gid] = {}
        for slot in SLOTS:
            # Unique fake token sequence; variable lengths force no-padding grouping.
            groups[gid][slot] = (n,) + (7,) * (1 + n % 3)
            n += 1
    return groups

def expected(ids):
    n = ids[0]
    return [n * 0.125 - 100, math.sin(n)]

def fake_model(ids):
    assert len({len(row) for row in ids}) == 1
    return [expected(row) for row in ids]

class StockAdapterTest(unittest.TestCase):
    def test_complete_raw_logit_assignment(self):
        groups = mock_fixture()
        seen = []
        def record(ids):
            seen.extend(map(tuple, ids))
            return fake_model(ids)
        out = infer_rows(groups, record, 7)
        self.assertEqual(len(seen), 1024)
        self.assertEqual(set(seen), {ids for roles in groups.values() for ids in roles.values()})
        self.assertEqual(out, {k: {s: expected(ids) for s, ids in v.items()} for k, v in groups.items()})
        # Includes arbitrary scores and exact ties without converting them to probabilities.
        self.assertTrue(all(len(v) == 8 for v in out.values()))

    def test_batch_invariance(self):
        groups = mock_fixture()
        self.assertEqual(infer_rows(groups, fake_model, 1), infer_rows(groups, fake_model, 32))

    def test_existing_scorer_transport_and_denominator(self):
        synthetic = {"manifest_sha256": FIXTURE_SHA256, "model_id": "SYNTHETIC transport test",
                     "model_sha256": "0" * 64,
                     "groups": infer_rows(mock_fixture(), fake_model, 8)}
        script = Path(__file__).with_name("stock-behavior-eligibility.cjs").resolve()
        js = ("const score=require(process.argv[1]).score;"
              "console.log(JSON.stringify(score(JSON.parse(require('fs').readFileSync(0,'utf8')))))")
        p = subprocess.run(["node", "-e", js, str(script)], input=json.dumps(synthetic),
                           text=True, check=True, capture_output=True)
        result = json.loads(p.stdout)
        self.assertEqual(result["model_id"], "SYNTHETIC transport test")
        self.assertEqual((result["prefixes"], result["receiver_prompts"], result["donor_readouts"]),
                         (128, 768, 256))
        self.assertEqual((len(result["frozen_pair_geometry"]), result["unpaired_prefixes"]), (56, 16))
        self.assertEqual(sum(stratum["prefixes"] for stratum in result["strata"]), 128)

    @unittest.skipUnless(os.environ.get("STOCK_TOKENIZER_PATH"), "pinned tokenizer not supplied")
    def test_real_tokenizer_geometry(self):
        groups, receipt = frozen_rows(Path(os.environ["STOCK_TOKENIZER_PATH"]))
        self.assertEqual(receipt["canonical_sha256"], FIXTURE_SHA256)
        self.assertEqual(receipt["upstream_negatives_detected"], 128)
        self.assertEqual(receipt["splice_indices_zero_based"], [41])
        self.assertEqual(sum(len(v) for v in groups.values()), 1024)
        self.assertEqual({len(ids) for v in groups.values() for ids in v.values()}, {57})

    def test_missing_group(self):
        groups = mock_fixture()
        groups.pop(next(iter(groups)))
        with self.assertRaisesRegex(ValueError, "prefix groups"):
            validate_groups(groups)

    def test_missing_donor(self):
        groups = mock_fixture()
        del groups[next(iter(groups))]["donorIndependent"]
        with self.assertRaisesRegex(ValueError, "slots"):
            validate_groups(groups)

    def test_duplicate_ids(self):
        groups = mock_fixture()
        roles = groups[next(iter(groups))]
        roles["donorRelay"] = roles["pass0"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_groups(groups)

    def test_bad_batch_size(self):
        with self.assertRaisesRegex(ValueError, "batch size"):
            infer_rows(mock_fixture(), fake_model, 0)

    def test_non_finite(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            infer_rows(mock_fixture(), lambda x: [(float("nan"), 1)] * len(x), 4)

    def test_short_batch(self):
        with self.assertRaisesRegex(ValueError, "batch output"):
            infer_rows(mock_fixture(), lambda x: [(0, 1)] * (len(x)-1), 4)

    def test_wrong_logit_cardinality(self):
        with self.assertRaisesRegex(ValueError, "wrong-size"):
            infer_rows(mock_fixture(), lambda x: [(0, 1, 2)] * len(x), 4)

if __name__ == "__main__":
    unittest.main(verbosity=2)
