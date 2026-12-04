import json
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from src.config import PROJECT_ROOT


class PublishedEvidenceTests(unittest.TestCase):
    def test_confusion_matrices_reconcile_to_historical_metrics(self):
        directory = Path(PROJECT_ROOT) / 'artifacts' / 'metrics'
        for name in ('baseline_test_metrics.json', 'bert_test_metrics.json'):
            with self.subTest(name=name):
                record = json.loads((directory / name).read_text(encoding='utf-8'))
                cm = np.asarray(record['confusion_matrix'])
                actual = np.repeat([0, 0, 1, 1], cm.flatten())
                predicted = np.repeat([0, 1, 0, 1], cm.flatten())
                self.assertEqual(len(actual), 3949)
                for key, statistic in [('macro_f1', f1_score), ('macro_precision', precision_score),
                                       ('macro_recall', recall_score)]:
                    self.assertAlmostEqual(record[key], statistic(actual, predicted, average='macro'))

    def test_source_release_omits_row_level_evidence(self):
        self.assertFalse((Path(PROJECT_ROOT) / "artifacts/metrics/error_cases.json").exists())
