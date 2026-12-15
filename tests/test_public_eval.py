import json
import unittest
from pathlib import Path

import numpy as np

from inno_medical_drug_trace import metrics
from inno_medical_drug_trace.fda_data import flatten_record, normalize_availability, parse_date
from inno_medical_drug_trace.persistence import FEATURE_NAMES, build_features


ROOT = Path(__file__).resolve().parents[1]


class TestMetrics(unittest.TestCase):
    def test_auc_perfect_and_randomish(self):
        y = np.array([0, 0, 1, 1])
        self.assertGreaterEqual(metrics.roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 0.99)
        ap = metrics.average_precision(y, np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertGreater(ap, 0.9)

    def test_logistic_separates(self):
        rng = np.random.default_rng(0)
        X = np.concatenate([rng.normal(0, 1, (80, 2)), rng.normal(2, 1, (80, 2))])
        X = np.c_[np.ones(len(X)), X]
        y = np.array([0] * 80 + [1] * 80)
        w = metrics.fit_logistic_ridge(X, y, l2=0.1)
        p = metrics.predict_proba(X, w)
        self.assertGreater(metrics.roc_auc(y, p), 0.85)


class TestFdaNormalize(unittest.TestCase):
    def test_parse_and_availability(self):
        self.assertEqual(parse_date("03/01/2022").isoformat(), "2022-03-01")
        self.assertEqual(normalize_availability("Unavailable, 45 days"), "unavailable")
        self.assertEqual(normalize_availability("Limited Availability"), "limited")
        flat = flatten_record(
            {
                "package_ndc": "0000-0000-01",
                "generic_name": "Test",
                "status": "Current",
                "availability": "Available",
                "therapeutic_category": ["Anesthesia"],
                "initial_posting_date": "01/15/2024",
                "dosage_form": "Injection",
                "company_name": "Acme",
            },
            as_of=parse_date("2024-02-01"),
        )
        self.assertEqual(flat["status"], "current")
        self.assertEqual(flat["therapeutic_category"], "Anesthesia")
        self.assertEqual(flat["age_days"], 17)


class TestPersistenceFeatures(unittest.TestCase):
    def test_feature_vector_complete(self):
        from collections import Counter

        row = {
            "age_days": 100,
            "availability": "unavailable",
            "company_name": "Acme",
            "therapeutic_category": "Anesthesia",
            "dosage_form": "Injection",
            "initial_posting_date": "2024-01-01",
        }
        feats = build_features(row, Counter({"Acme": 3}), Counter({"Anesthesia": 5}), parse_date("2024-06-01"))
        self.assertEqual(set(feats), set(FEATURE_NAMES))


class TestResultsArtifact(unittest.TestCase):
    def test_results_json_present_after_local_run(self):
        path = ROOT / "results" / "results.json"
        if not path.exists():
            self.skipTest("results/results.json not generated yet")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("maturity_level"), 5)
        self.assertIn("headline", data)
        self.assertIn("persistence_ranking", data)
        auroc = data["headline"].get("resolution_28d_auroc_model")
        self.assertIsNotNone(auroc)
        self.assertGreater(float(auroc), 0.5)


if __name__ == "__main__":
    unittest.main()
