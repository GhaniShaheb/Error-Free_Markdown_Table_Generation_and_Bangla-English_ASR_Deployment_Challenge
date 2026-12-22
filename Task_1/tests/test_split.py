"""Tests for the grouped dev/held-out split: reproducibility, group separation, counts, safeguards."""
import contextlib
import io
import random
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import make_split as ms


def make_texts(n_unique=40, duplicates=(3, 3, 7, 7, 7)):
    """n_unique distinct raw tables, then extra copies of some of them (rows n_unique..)."""
    texts = [f"| A |\n|---|\n| {i} |" for i in range(n_unique)]
    texts += [texts[i] for i in duplicates]
    return texts


class ReproducibilityTests(unittest.TestCase):
    def test_same_seed_gives_identical_split(self):
        texts = make_texts()
        pd.testing.assert_frame_equal(ms.build_split(texts, seed=7, forced_dev_rows=[]),
                                      ms.build_split(texts, seed=7, forced_dev_rows=[]))

    def test_different_seed_gives_a_different_heldout_set(self):
        texts = make_texts(60)
        held = lambda seed: set(ms.build_split(texts, seed=seed, forced_dev_rows=[]).query("split == 'heldout'")["row_id"])
        self.assertNotEqual(held(1), held(2))

    def test_assignment_does_not_depend_on_row_order(self):
        texts = make_texts()
        shuffled = texts[:]
        random.Random(0).shuffle(shuffled)
        original = ms.build_split(texts, seed=5, forced_dev_rows=[])
        reordered = ms.build_split(shuffled, seed=5, forced_dev_rows=[])
        by_text_a = dict(zip(texts, original["split"]))
        by_text_b = dict(zip(shuffled, reordered["split"]))
        self.assertEqual(by_text_a, by_text_b)

    def test_ranking_rule_is_pinned(self):
        # Guards against accidental changes of the ranking rule: the split would silently change.
        self.assertEqual(ms._rank_key(42, "abc"), "d10911c48cfb7fd506854e433150acb411a1a8d5001f05c59a763fd5bd1498d9")


class GroupSeparationTests(unittest.TestCase):
    def test_identical_raw_texts_never_cross_the_split(self):
        texts = make_texts()
        split = ms.build_split(texts, seed=11, forced_dev_rows=[])
        for text in set(texts):
            rows = [i for i, t in enumerate(texts) if t == text]
            self.assertEqual(len({split.at[i, "split"] for i in rows}), 1)
        dev = {texts[i] for i in split.query("split == 'dev'")["row_id"]}
        held = {texts[i] for i in split.query("split == 'heldout'")["row_id"]}
        self.assertFalse(dev & held)

    def test_verify_split_accepts_a_valid_split(self):
        texts = make_texts()
        split = ms.build_split(texts, forced_dev_rows=[])
        self.assertTrue(ms.verify_split(split, texts, [])["no_raw_text_in_both_sets"])

    def test_verify_split_catches_a_leak(self):
        texts = make_texts()
        split = ms.build_split(texts, seed=3, forced_dev_rows=[])
        duplicate_row = len(texts) - 1                          # a copy of text 7
        original_row = 7
        split.loc[split["row_id"] == duplicate_row, "split"] = (
            "heldout" if split.at[original_row, "split"] == "dev" else "dev")
        with self.assertRaises(ValueError):
            ms.verify_split(split, texts, [])

    def test_verify_split_catches_missing_rows_and_bad_labels(self):
        texts = make_texts()
        split = ms.build_split(texts, forced_dev_rows=[])
        with self.assertRaises(ValueError):
            ms.verify_split(split.iloc[:-1], texts, [])
        bad = split.copy()
        bad.loc[0, "split"] = "test"
        with self.assertRaises(ValueError):
            ms.verify_split(bad, texts, [])


class CountTests(unittest.TestCase):
    def test_group_and_row_counts(self):
        texts = make_texts(40)                                   # 40 groups, 45 rows
        split = ms.build_split(texts, seed=1, heldout_fraction=0.2, forced_dev_rows=[])
        checks = ms.verify_split(split, texts, [], 0.2)
        self.assertEqual(checks["groups_total"], 40)
        self.assertEqual(checks["groups_heldout"], 8)             # round(0.2 * 40)
        self.assertEqual(checks["groups_dev"], 32)
        self.assertEqual(checks["rows_dev"] + checks["rows_heldout"], 45)
        self.assertEqual(len(split), 45)

    def test_rounding_uses_half_up(self):
        texts = make_texts(25, duplicates=())                      # 0.2 * 25 = 5.0 groups
        self.assertEqual((ms.build_split(texts, forced_dev_rows=[])["split"] == "heldout").sum(), 5)
        self.assertEqual((ms.build_split(make_texts(5, duplicates=()), heldout_fraction=0.5,
                                         forced_dev_rows=[])["split"] == "heldout").sum(), 3)   # 2.5 -> 3

    def test_invalid_fraction_rejected(self):
        for bad in (0, 1, -0.1, 1.5):
            with self.assertRaises(ValueError):
                ms.build_split(make_texts(), heldout_fraction=bad, forced_dev_rows=[])


class ForcedDevTests(unittest.TestCase):
    def test_default_forced_list_matches_the_requirement(self):
        self.assertEqual(ms.DEFAULT_FORCED_DEV_ROWS,
                         [0, 1, 10, 17, 23, 30, 31, 32, 33, 34, 35, 36, 37, 79, 81, 84, 87, 94, 95, 96, 97, 98])

    def test_forced_rows_pull_their_whole_group_into_dev(self):
        texts = make_texts()                                     # rows 40, 41 are copies of text 3 (row 3)
        for seed in range(30):                                   # whatever the seed, the group stays in dev
            split = ms.build_split(texts, seed=seed, forced_dev_rows=[40])
            for row in (3, 40, 41):
                self.assertEqual(split.at[row, "split"], "dev")
                self.assertTrue(split.at[row, "forced_dev"])

    def test_forced_rows_are_always_in_dev(self):
        texts = make_texts(60)
        forced = [0, 1, 10, 17, 23]
        for seed in range(20):
            split = ms.build_split(texts, seed=seed, forced_dev_rows=forced)
            self.assertTrue((split.loc[forced, "split"] == "dev").all())

    def test_out_of_range_forced_row_is_rejected(self):
        with self.assertRaises(ValueError):
            ms.build_split(make_texts(10, duplicates=()), forced_dev_rows=[99])

    def test_too_many_forced_groups_is_rejected(self):
        texts = make_texts(10, duplicates=())
        with self.assertRaises(ValueError):
            ms.build_split(texts, forced_dev_rows=list(range(10)))

    def test_parse_row_spec(self):
        self.assertEqual(ms.parse_row_spec("0,1, 10,30-33"), [0, 1, 10, 30, 31, 32, 33])


class IndependenceFromReferenceTests(unittest.TestCase):
    def _csv(self, folder, name, responses):
        path = Path(folder) / name
        pd.DataFrame({"raw_response": make_texts(30), "response": responses}).to_csv(path, index=False)
        return path

    def _run(self, argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return ms.main(argv)

    def test_split_ignores_the_response_column(self):
        with tempfile.TemporaryDirectory() as folder:
            a = self._csv(folder, "a.csv", [f"SECRET_A_{i}" for i in range(35)])
            b = self._csv(folder, "b.csv", [f"completely different {i}" for i in range(35)])
            for name, path in (("a", a), ("b", b)):
                self._run(["--csv", str(path), "--out", str(Path(folder) / f"{name}_split.csv"),
                           "--summary", str(Path(folder) / f"{name}.json"), "--forced-dev-rows", "0,1"])
            self.assertEqual((Path(folder) / "a_split.csv").read_text(), (Path(folder) / "b_split.csv").read_text())
            for produced in Path(folder).glob("a*"):
                if produced.name != "a.csv":
                    self.assertNotIn("SECRET_A", produced.read_text(encoding="utf-8"))


class CommandLineTests(unittest.TestCase):
    def _run(self, argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return ms.main(argv)

    def test_end_to_end_files_and_safeguards(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder) / "d.csv"
            pd.DataFrame({"raw_response": make_texts(40), "response": ["x"] * 45}).to_csv(csv_path, index=False)
            before = csv_path.read_bytes()
            out, summ = Path(folder) / "split.csv", Path(folder) / "summary.json"
            args = ["--csv", str(csv_path), "--out", str(out), "--summary", str(summ), "--forced-dev-rows", "0,3"]

            summary = self._run(args)
            self.assertEqual(csv_path.read_bytes(), before)                       # original untouched
            frame = pd.read_csv(out)
            self.assertEqual(list(frame.columns), ["row_id", "group_id", "group_size", "split", "forced_dev", "raw_sha256"])
            self.assertEqual(len(frame), 45)
            self.assertEqual(summary["splits"]["heldout"]["groups"], 8)
            self.assertEqual(summary["splits"]["dev"]["groups"], 32)

            content = out.read_text()
            self._run(args)                                                         # identical re-run is fine
            self.assertEqual(out.read_text(), content)
            with self.assertRaises(SystemExit):                                     # a different split is refused...
                self._run(args + ["--seed", "999"])
            self.assertEqual(out.read_text(), content)
            self._run(args + ["--seed", "999", "--force"])                          # ...unless forced
            self.assertNotEqual(out.read_text(), content)


if __name__ == "__main__":
    unittest.main()
