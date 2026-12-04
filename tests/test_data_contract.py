import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import load_and_validate_data, split_data


class DatasetContractTests(unittest.TestCase):
    def load(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reviews.csv'
            pd.DataFrame(rows, columns=['text', 'label']).to_csv(path, index=False)
            return load_and_validate_data(path, return_audit=True)

    def test_fractional_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, '0.*1'):
            self.load([('A fictional room', 0.9), ('A fictional breakfast', 1)])

    def test_case_and_unicode_variants_are_removed_before_split(self):
        rows = [('Café ROOM', 1), ('<b>cafe\u0301 room</b>', 1), ('cafe room', 1),
                ('Check-in line', 0), ('check-in line', 1)]
        rows += [(f'Fictional review {label} example {i}', label)
                 for label in (0, 1) for i in range(30)]
        df, audit = self.load(rows)
        self.assertEqual(len(df), 61)
        self.assertEqual(audit['conflicting_label_row_count'], 2)
        self.assertEqual(audit['normalized_duplicates_removed'], 2)
        first = split_data(df)
        second = split_data(df)
        for before, after in zip(first, second):
            pd.testing.assert_frame_equal(before, after)
        self.assertEqual(sum(len(split) for split in first), 61)


    def test_missing_labels_are_discarded_and_counted(self):
        data, audit = self.load([('Fictional unlabeled item', None), ('Fictional rated item', 1)])
        self.assertEqual(len(data), 1)
        self.assertEqual(audit['missing_label_count'], 1)
        self.assertEqual(audit['total_dropped'], 1)


    def test_baseline_training_entrypoint_saves_small_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [(f"{description} example {i}", label)
                    for description, label in (("fictional clean room", 1), ("fictional noisy hall", 0))
                    for i in range(40)]
            csv_path = root / "synthetic.csv"
            pd.DataFrame(rows, columns=["text", "label"]).to_csv(csv_path, index=False)
            run_path = root / "run"
            env = dict(os.environ, BERT_DATA_PATH=str(csv_path), BERT_RUN_DIR=str(run_path),
                       MPLBACKEND="Agg", HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8")
            code = (
                "from unittest.mock import patch; "
                "from src import train_baseline; "
                "from src.predict import predict_baseline; "
                "with_clock = patch.object(train_baseline, 'perf_counter', return_value=1.0); "
                "with_clock.start(); train_baseline.train_and_evaluate_baseline(); with_clock.stop(); "
                "assert predict_baseline('fictional clean room')['label_id'] == 1"
            )
            result = subprocess.run([sys.executable, "-c", code], env=env,
                                    capture_output=True, text=True, encoding="utf-8", timeout=45)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((run_path / "model/baseline_tfidf_lr.joblib").is_file())
            self.assertTrue((run_path / "metrics/baseline_validation_metrics.json").is_file())
