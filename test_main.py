import unittest, json
from pathlib import Path
from main import run


class Checks(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(Path("sample.json").read_text(encoding="utf8"))

    def test_demo(self):
        result = run(self.data)
        self.assertTrue(result)
        json.dumps(result, allow_nan=False)

    def test_ranking(self):
        self.assertEqual(run(self.data)["evidence"][0]["source"], "PO-07")

    def test_unknown(self):
        self.data["question"] = "volcano magma basalt"
        self.assertEqual(run(self.data)["status"], "abstain")

    def test_fabrication(self):
        from unittest.mock import patch

        with patch(
            "main.generate", return_value={"source": "PO-07", "quote": "made up"}
        ):
            self.assertEqual(run(self.data, "mock")["status"], "citation rejected")
