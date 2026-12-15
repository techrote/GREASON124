import copy
import tempfile
import unittest
from pathlib import Path

from riddles import build, digest, make, read_rows, validate, validate_overlay, write_rows


class QuartetTest(unittest.TestCase):
    def review(self, row):
        return dict(id=row["id"], source="editor-example", model_revision="none",
                    intro="The velvet curtain rises for an audience of ghosts.",
                    edge="A ribbon leads from {a} toward {b}.",
                    assignment="The final ledger at {a} records {v}.",
                    question="Which exhibit do you discover by following the ribbons from {start} to the end?",
                    reviewed_by="example-editor", decision="approved", base_sha256=digest(row))

    def test_world_matrix(self):
        for split in ("train", "dev", "lexical", "transfer"):
            for i in range(100):
                row = make(42, split, i)
                validate(row)
                self.assertEqual(row, make(42, split, i))
                self.assertEqual(sum(w["cue"] == w["answer"] for w in row["worlds"]), 2)

    def test_reject_mutations(self):
        for field, value in [("answer", "?"), ("prompt", "hint"), ("choices", ["m"])]:
            row = copy.deepcopy(make(42, "train", 0))
            row["worlds"][2][field] = value
            with self.assertRaises(ValueError):
                validate(row)

    def test_review_gate(self):
        row = make(42, "train", 0)
        review = self.review(row)
        edited = make(42, "train", 0, validate_overlay(review, row))
        validate(edited)
        self.assertIn(review["intro"], edited["worlds"][0]["prompt"])
        self.assertEqual([w["answer"] for w in row["worlds"]], [w["answer"] for w in edited["worlds"]])
        self.assertEqual([w["trail"] for w in row["worlds"]], [w["trail"] for w in edited["worlds"]])
        for mutation in [{"decision":"pending"}, {"base_sha256":"x"}, {"intro":"Answer A."}, {"edge":"One way to {a}."},
                         {"edge":"{a.__class__} toward {b}."}, {"edge":"{a} to {b!r}."}, {"reviewed_by":"REPLACE"}]:
            with self.assertRaises(ValueError):
                validate_overlay(dict(review, **mutation),row)
        validate_overlay(dict(review,decision="pending"),row,preview=True)

    def test_splits_and_editorial(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            a=build(d/"original",42,8,4)
            for p,q in [("train","dev"),("train","lexical"),("lexical","train"),("train","transfer")]:
                names=lambda s: {x for r in s for w in r["worlds"] for x in [*w["items"], *w["edges"]]}
                self.assertFalse(names(a[p]) & names(a[q]))
            review=self.review(a["train"][0])
            write_rows(d/"review.jsonl",[review])
            build(d/"edited",42,8,4,d/"review.jsonl")
            self.assertEqual(a["lexical"],read_rows(d/"edited"/"lexical.jsonl"))
            self.assertIn("editorial",read_rows(d/"edited"/"train.jsonl")[0])
            write_rows(d/"review.jsonl",[self.review(a["dev"][0])])
            with self.assertRaises(ValueError):
                build(d/"rejected",42,8,4,d/"review.jsonl")


if __name__=="__main__":
    unittest.main()
