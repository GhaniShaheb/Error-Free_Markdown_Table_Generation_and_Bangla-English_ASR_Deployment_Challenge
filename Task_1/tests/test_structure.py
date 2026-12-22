import unittest
from table_repair import correct_table, repair_with_audit, RepairConfig

SOURCE = """|0|1|2|3|
|---|---:|---|:---|
||Amount in Taka|Amount in Taka|Amount in Taka|
|Particulars|2023||2022|
|Sales|1,001|1,001|9|
|Fees|(234)|(234)|8|
|Cash|72|72|7|"""


class StructureTests(unittest.TestCase):
    def test_preserve_alignment_and_amounts(self):
        self.assertEqual(correct_table(SOURCE), """| Particulars | 2023 | 2022 |
| --- | ---: | :--- |
| Sales | 1,001 | 9 |
| Fees | (234) | 8 |
| Cash | 72 | 7 |""")

    def test_one_different_value_prevents_merge(self):
        self.assertIn("72 | 71", correct_table(SOURCE.replace("72|72","72|71")))

    def test_distinct_periods_prevent_merge(self):
        self.assertIn("72 | 72",correct_table(SOURCE.replace("2023||","2023|2021|")))

    def test_weak_evidence(self):
        self.assertIn("1,001 | 1,001",correct_table(SOURCE.split("|Cash")[0]))

    def test_labelled_header_stays(self):
        self.assertTrue(correct_table(SOURCE.replace("0|1","Name|1")).startswith("| Name |"))

    def test_disabled(self):
        cfg = RepairConfig(promote_header=False, consolidate_header=False)
        self.assertTrue(repair_with_audit(SOURCE,cfg).markdown.startswith("| 0 |"))

    def test_date_header(self):
        t=SOURCE.replace("2023","31-Mar-23").replace("2022","31 March 2022")
        self.assertIn("31-Mar-23 | 31 March 2022",correct_table(t))

    def test_non_header_stops_scan(self):
        t=SOURCE.replace("|Particulars", "|Assets||||\n|Particulars")
        self.assertIn("Assets",correct_table(t))

    def test_no_numerical_row_removal(self):
        t=SOURCE+"\n|Cash|72|72|7|"
        self.assertEqual(repair_with_audit(t,RepairConfig(collapse_rows=True)).markdown.count("Cash"),2)

    def test_duplicate_text_optional(self):
        t=SOURCE+"\n|Expenses||||\n|Expenses||||"
        self.assertEqual(correct_table(t).count("Expenses"),2)
        self.assertEqual(repair_with_audit(t,RepairConfig(collapse_rows=True)).markdown.count("Expenses"),1)

    def test_idempotent(self):
        self.assertEqual(correct_table(correct_table(SOURCE)),correct_table(SOURCE))

    def test_audit(self):
        result=repair_with_audit(SOURCE)
        self.assertEqual([e["rule"] for e in result.audit if e["tier"]=="B"],
                         ["consolidate_header","consolidate_header","merge_columns"])

    def test_plain_large_number_is_not_a_date(self):
        t="|0|1|2|\n|---|---|---|\n||12345678|87654321|\n|Cash|3|4|"
        self.assertTrue(correct_table(t).startswith("| 0 |"))

    def test_separate_periods_stay(self):
        t=SOURCE.replace("|Particulars","||2020||2019|\n|Particulars")
        self.assertIn("2020",correct_table(t))
