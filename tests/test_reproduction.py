import runpy
import sys
import tempfile
import unittest
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import analyze


class Reproduction(unittest.TestCase):
    def test_answers(self):
        with tempfile.TemporaryDirectory() as folder:
            analyze.calculate(ROOT/"measurements/answers",Path(folder))

    def test_retrieval(self):
        import shutil
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            src=ROOT/"measurements/retrieval"
            dest=Path(folder)
            shutil.copyfile(src/"per_query.csv",dest/"per_query.csv")
            with patch.object(sys,"argv",["stats","--run",folder]), patch("builtins.print"):
                runpy.run_path(str(ROOT/"scripts/11_retrieval_stats.py"),run_name="__main__")
            pd.testing.assert_frame_equal(pd.read_csv(src/"paired_comparisons.csv"),
                                          pd.read_csv(dest/"paired_comparisons.csv"))
