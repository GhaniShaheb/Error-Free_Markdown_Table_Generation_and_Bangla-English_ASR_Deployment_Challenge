"""Runner tests: it must never read or use the reference column."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import run_corrections


class RunnerTests(unittest.TestCase):
    def _make_csv(self, folder):
        path = Path(folder) / "data.csv"
        pd.DataFrame({
            "raw_response": ["| A |\n|---|\n| 1 |", "Here:\nB | C\n--- | ---\n2 | 3"],
            "response": ["SECRET_REFERENCE_MARKER_1", "SECRET_REFERENCE_MARKER_2"],
        }).to_csv(path, index=False)
        return path

    def _run(self, argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_corrections.main(argv)

    def test_reference_column_never_appears_in_outputs_and_input_is_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path = self._make_csv(folder)
            before = csv_path.read_bytes()
            out, audit = Path(folder) / "pred.csv", Path(folder) / "audit.jsonl"
            summary = self._run(["--csv", str(csv_path), "--out", str(out), "--audit", str(audit)])

            self.assertEqual(csv_path.read_bytes(), before)
            predictions, audit_text = pd.read_csv(out, dtype=str), audit.read_text(encoding="utf-8")
            self.assertEqual(list(predictions.columns), ["row_id", "predicted_response"])
            self.assertEqual(len(predictions), 2)
            self.assertNotIn("SECRET_REFERENCE_MARKER", out.read_text(encoding="utf-8"))
            self.assertNotIn("SECRET_REFERENCE_MARKER", audit_text)
            self.assertEqual(summary["records"], 2)
            self.assertEqual(len(audit_text.strip().split("\n")), 2)
            self.assertEqual(json.loads(audit_text.split("\n")[0])["row_id"], 0)

    def test_loader_reads_only_the_requested_column(self):
        with tempfile.TemporaryDirectory() as folder:
            texts = run_corrections.load_raw_column(str(self._make_csv(folder)), "raw_response")
            self.assertEqual(len(texts), 2)
            self.assertTrue(all("SECRET" not in t for t in texts))

    def test_ablation_switch_is_applied(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder) / "d.csv"
            pd.DataFrame({"raw_response": ["| A | B |\n|---|---|\n| 1 |"], "response": ["x"]}).to_csv(csv_path, index=False)
            for disabled, expected_last_row in (([], "| 1 |  |"), (["pad_short_rows"], "| 1 |")):
                out = Path(folder) / "p.csv"
                self._run(["--csv", str(csv_path), "--out", str(out), "--audit", str(Path(folder) / "a.jsonl"),
                           "--disable", *disabled] if disabled else
                          ["--csv", str(csv_path), "--out", str(out), "--audit", str(Path(folder) / "a.jsonl")])
                predicted = pd.read_csv(out, dtype=str)["predicted_response"][0]
                self.assertEqual(predicted.split("\n")[-1], expected_last_row)

    def test_unknown_switch_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(SystemExit):
                self._run(["--csv", str(self._make_csv(folder)), "--disable", "not_a_rule"])

    def test_missing_column_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(SystemExit):
                self._run(["--csv", str(self._make_csv(folder)), "--raw-col", "nope"])


if __name__ == "__main__":
    unittest.main()
