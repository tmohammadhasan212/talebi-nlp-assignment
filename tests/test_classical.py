"""Held-out fixtures exercise selection, feature fitting, and inference wiring."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sentiment import classical
from sentiment.classical import _top_terms, predict, run, token_oov


class ClassicalTests(unittest.TestCase):
    def test_oov_counts_occurrences_and_zero_vectors(self):
        result = token_oov([["known", "new", "new"], ["missing"], []], {"known": 0})
        self.assertEqual(result["oov_tokens"], 3)
        self.assertEqual(result["total_tokens"], 4)
        self.assertEqual(result["rate"], 0.75)
        self.assertEqual(result["all_oov_nonempty_documents"], 1)
        self.assertEqual(result["empty_documents"], 1)
        self.assertEqual(result["zero_vector_documents"], 2)
        self.assertEqual(token_oov([[]], {})["rate"], 0.0)

    def test_lexical_terms_have_correct_class_sign(self):
        vectorizer = CountVectorizer(tokenizer=str.split, token_pattern=None)
        vectorizer.fit(["bad good ! 123"])
        model = LogisticRegression()
        model.classes_ = np.array([0, 1])
        model.coef_ = np.array([[{"bad": -2, "good": 3, "!": 99, "123": -99}[term] for term in vectorizer.get_feature_names_out()]])
        terms = _top_terms(model, vectorizer)
        self.assertEqual(terms["negative"], [{"term": "bad", "weight": -2.0}])
        self.assertEqual(terms["positive"], [{"term": "good", "weight": 3.0}])

    def test_complete_run_uses_training_vocabulary_and_covers_test_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            splits, output = root / "splits", root / "output"
            splits.mkdir()
            rows = {
                "train": [(f"train-{i}", text, label) for i, (text, label) in enumerate([
                    ("عالی خوشمزه خوب سریع تمیز لذیذ", 1),
                    ("عالی خوب خوشمزه محبوب", 1),
                    ("خوب سریع تمیز عالی", 1),
                    ("لذیذ خوشمزه عالی", 1),
                    ("بد سرد افتضاح دیر کثیف خراب", 0),
                    ("بد افتضاح سرد نامحبوب", 0),
                    ("کثیف دیر بد خراب", 0),
                    ("افتضاح سرد خراب", 0),
                ])],
                "validation": [("val-pos", "عالی خوب validationexclusive", 1), ("val-neg", "بد افتضاح", 0)],
                "test": [("test-positive", "عالی خوشمزه", 1), ("test-negative", "بد افتضاح", 0), ("test-oov", "testexclusive", 0), ("test-empty", "", 1)],
            }
            for split, values in rows.items():
                with (splits / f"{split}.csv").open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["id", "text", "label"])
                    writer.writerows(values)
            stage = {"validation_complete": False}
            original_ablations, original_reader = classical._validation_ablations, classical.read_split

            def finish_ablations(*args):
                result = original_ablations(*args)
                stage["validation_complete"] = True
                return result

            def guarded_reader(directory, split):
                values = original_reader(directory, split)
                if split == "test":
                    self.assertTrue(stage["validation_complete"], "test read must follow every validation experiment")
                    # Inference must not inspect test labels, even if provided by
                    # the data reader in normal use.
                    return [SimpleNamespace(id=r.id, text=r.text) for r in values]
                return values

            with patch.object(classical, "_validation_ablations", side_effect=finish_ablations), patch.object(classical, "read_split", side_effect=guarded_reader):
                report = run(splits, output)
            self.assertEqual(json.loads((output / "experiments.json").read_text()), report)
            self.assertEqual(set(report["models"]), {"nb_bow", "nb_tfidf", "lr_bow", "lr_tfidf"})
            for name, entry in report["models"].items():
                bundle = joblib.load(output / entry["model_file"])
                self.assertIsInstance(bundle["model"], MultinomialNB if name.startswith("nb") else LogisticRegression)
                self.assertIsInstance(bundle["vectorizer"], CountVectorizer if name.endswith("bow") else TfidfVectorizer)
                self.assertNotIn("validationexclusive", bundle["vectorizer"].vocabulary_)
                self.assertNotIn("testexclusive", bundle["vectorizer"].vocabulary_)
                with (output / entry["predictions_file"]).open(newline="") as handle:
                    reader = csv.DictReader(handle)
                    self.assertEqual(reader.fieldnames, ["id", "prediction"])
                    actual = list(reader)
                self.assertEqual([r["id"] for r in actual], [r[0] for r in rows["test"]])
                self.assertTrue(all(r["prediction"] in {"0", "1"} for r in actual))
                self.assertEqual([r["prediction"] for r in actual[:2]], ["1", "0"])
                inferred = predict(output / entry["model_file"], [r[1] for r in rows["test"]])
                self.assertEqual(inferred, [int(r["prediction"]) for r in actual])
                self.assertEqual(predict(output / entry["model_file"], []), [])
                sweep = entry["validation_sweep"]
                best = max(row["validation_macro_f1"] for row in sweep)
                parameter = "alpha" if name.startswith("nb") else "C"
                first_best = next(row[parameter] for row in sweep if row["validation_macro_f1"] == best)
                self.assertEqual(entry["selected_parameters"], {parameter: first_best})
                if parameter == "alpha":
                    self.assertEqual([r["alpha"] for r in sweep], [0.01, 0.1, 1.0, 10.0])
            ablation = report["preprocessing_ablation"]
            self.assertEqual(ablation["controlled_model"]["C"], 1.0)
            self.assertEqual(len(ablation["rows"]), 5)
            for representation in report["representations"].values():
                self.assertEqual(representation["oov"]["test"]["all_oov_nonempty_documents"], 1)
                self.assertEqual(representation["oov"]["test"]["empty_documents"], 1)


if __name__ == "__main__":
    unittest.main()
