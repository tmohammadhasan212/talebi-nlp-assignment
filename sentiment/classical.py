"""Train-only unigram baselines, validation selection, and held-out predictions.

Run ``python -m sentiment.classical --split-dir data/splits --output-dir runs/classical``.
``predict(path, texts)`` loads a model produced by this module; joblib files must
only be loaded from your own trusted training runs (pickle can execute code).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB

from sentiment.data import read_split
from sentiment.text import tokenize


BASE_PREPROCESSING = {"normalization": True, "stopwords": "safe", "stemming": True}
ALPHAS = (0.01, 0.1, 1.0, 10.0)
CS = (0.1, 1.0, 10.0)


def _tokens(texts: Iterable[str], preprocessing: dict) -> list[list[str]]:
    return [list(tokenize(text, **preprocessing)) for text in texts]


def _documents(tokens: list[list[str]]) -> list[str]:
    return [" ".join(document) for document in tokens]


def _vectorizer(representation: str):
    # Tokenization has already happened. str.split is importable/pickle-safe even
    # when this file runs as __main__, and preserves our exact token vocabulary.
    cls = {"bow": CountVectorizer, "tfidf": TfidfVectorizer}[representation]
    return cls(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 1))


def _estimator(family: str, value: float):
    if family == "nb":
        return MultinomialNB(alpha=value)
    if family == "lr":
        return LogisticRegression(C=value, solver="liblinear", max_iter=2000, random_state=42)
    raise ValueError(f"Unknown model family: {family}")


def token_oov(tokens: list[list[str]], vocabulary: dict) -> dict:
    """Count token occurrences, rather than distinct types; empty rate is 0."""
    total = sum(map(len, tokens))
    missing = sum(token not in vocabulary for doc in tokens for token in doc)
    return {
        "oov_tokens": missing,
        "total_tokens": total,
        "rate": missing / total if total else 0.0,
        "documents": len(tokens),
        "empty_documents": sum(not doc for doc in tokens),
        "all_oov_nonempty_documents": sum(bool(doc) and all(t not in vocabulary for t in doc) for doc in tokens),
        "zero_vector_documents": sum(all(t not in vocabulary for t in doc) for doc in tokens),
    }


def _top_terms(model, vectorizer, count: int = 5) -> dict:
    """Binary sklearn LR coef_[0] is the log-odds weight for classes_[1]."""
    if model.classes_.tolist() != [0, 1]:
        raise ValueError("Top terms require classes 0=negative and 1=positive")
    terms = vectorizer.get_feature_names_out()
    weights = model.coef_[0]
    lexical = [i for i, term in enumerate(terms) if term.isalpha()]
    negative = sorted((i for i in lexical if weights[i] < 0), key=lambda i: (weights[i], terms[i]))[:count]
    positive = sorted((i for i in lexical if weights[i] > 0), key=lambda i: (-weights[i], terms[i]))[:count]
    return {
        "negative": [{"term": str(terms[i]), "weight": float(weights[i])} for i in negative],
        "positive": [{"term": str(terms[i]), "weight": float(weights[i])} for i in positive],
        "interpretation": "Signed class-1 log-odds coefficients; negative weights favor class 0. Alphabetic unigram features only; stemmed when stemming is enabled.",
    }


def predict(model_path: str | Path, texts: Iterable[str]) -> list[int]:
    """Predict with a trusted local joblib bundle. Never load untrusted files."""
    bundle = joblib.load(model_path)
    documents = _documents(_tokens(texts, bundle["preprocessing"]))
    if not documents:
        return []
    return bundle["model"].predict(bundle["vectorizer"].transform(documents)).astype(int).tolist()


def _write_predictions(path: Path, records, predictions) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "prediction"])
        writer.writerows((record.id, int(prediction)) for record, prediction in zip(records, predictions, strict=True))


def _validation_ablations(records, labels, tokens) -> dict:
    variants = [
        ("baseline", BASE_PREPROCESSING.copy()),
        ("without_normalization", {**BASE_PREPROCESSING, "normalization": False}),
        ("without_stemming", {**BASE_PREPROCESSING, "stemming": False}),
        ("keep_all_stopwords", {**BASE_PREPROCESSING, "stopwords": "none"}),
        ("remove_all_stopwords_including_negation", {**BASE_PREPROCESSING, "stopwords": "all"}),
    ]
    ablations = []
    for name, preprocessing in variants:
        variant_tokens = tokens if name == "baseline" else {
            split: _tokens((r.text for r in records[split]), preprocessing) for split in ("train", "validation")
        }
        vectorizer = _vectorizer("bow")
        train = vectorizer.fit_transform(_documents(variant_tokens["train"]))
        validation = vectorizer.transform(_documents(variant_tokens["validation"]))
        model = _estimator("lr", 1.0).fit(train, labels["train"])
        ablations.append({
            "name": name, "preprocessing": preprocessing,
            "validation_macro_f1": float(f1_score(labels["validation"], model.predict(validation), labels=[0, 1], average="macro", zero_division=0)),
            "vocabulary_size": len(vectorizer.vocabulary_),
            "validation_oov": token_oov(variant_tokens["validation"], vectorizer.vocabulary_),
        })
    return {
        "controlled_model": {"family": "LogisticRegression", "representation": "bow", "C": 1.0, "solver": "liblinear", "random_state": 42},
        "protocol": "Each row changes one baseline preprocessing choice. Fit train only; compare validation macro F1. No test metrics or preprocessing selection from test.",
        "rows": ablations,
    }


def _read_checked(split_dir, split):
    records = list(read_split(split_dir, split))
    if not records:
        raise ValueError(f"{split} split must be nonempty")
    if any(not isinstance(record.id, str) or not record.id for record in records):
        raise ValueError(f"{split} IDs must be nonempty strings")
    if len({record.id for record in records}) != len(records):
        raise ValueError(f"Duplicate IDs in {split}")
    return records


def run(split_dir: str | Path, output_dir: str | Path) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = {split: _read_checked(split_dir, split) for split in ("train", "validation")}
    if {r.id for r in records["train"]} & {r.id for r in records["validation"]}:
        raise ValueError("Train and validation IDs overlap")
    if set(record.label for record in records["train"]) != {0, 1}:
        raise ValueError("Training data must include both binary classes 0 and 1")
    if any(record.label not in {0, 1} for record in records["validation"]):
        raise ValueError("Validation labels must be binary 0 or 1")
    labels = {split: np.array([record.label for record in values]) for split, values in records.items()}
    tokens = {split: _tokens((r.text for r in values), BASE_PREPROCESSING) for split, values in records.items()}
    documents = {split: _documents(values) for split, values in tokens.items()}
    result = {
        "schema_version": 1,
        "labels": {"0": "negative", "1": "positive"},
        "split_sizes": {split: len(values) for split, values in records.items()},
        "preprocessing": BASE_PREPROCESSING.copy(),
        "selection": "Maximum validation macro F1 (labels=[0,1], zero_division=0); ties select the first value in the ascending grid. All vocabulary/IDF/model fits use train only. Selected models are not refit on validation.",
        "features": "Token unigrams including preserved punctuation/emoji, min_df=1, no vocabulary cap; TF-IDF uses sklearn defaults (smoothed IDF, L2 normalization). Top-word reporting filters to alphabetic lexical unigrams.",
        "oov_definition": "Token occurrences after preprocessing absent from the train vocabulary / all preprocessed token occurrences. Zero denominator gives rate 0. All-OOV and empty documents map to zero vectors: NB uses its learned class prior and LR its intercept. OOV ignores context, word order, and semantic/domain shift; low OOV does not imply good accuracy.",
        "models": {},
        "representations": {},
    }
    fitted_vectorizers, fitted_models = {}, {}
    for representation in ("bow", "tfidf"):
        vectorizer = _vectorizer(representation)
        train = vectorizer.fit_transform(documents["train"])
        validation = vectorizer.transform(documents["validation"])
        result["representations"][representation] = {
            "vocabulary_size": len(vectorizer.vocabulary_),
            "oov": {"validation": token_oov(tokens["validation"], vectorizer.vocabulary_)},
        }
        fitted_vectorizers[representation] = vectorizer
        for family, parameter, grid in (("nb", "alpha", ALPHAS), ("lr", "C", CS)):
            sweep, best_model, best_score, best_value = [], None, -1.0, None
            for value in grid:
                model = _estimator(family, value).fit(train, labels["train"])
                score = float(f1_score(labels["validation"], model.predict(validation), labels=[0, 1], average="macro", zero_division=0))
                sweep.append({parameter: value, "validation_macro_f1": score})
                if score > best_score:
                    best_model, best_score, best_value = model, score, value
            name = f"{family}_{representation}"
            model_path = output / "models" / f"{name}.joblib"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": best_model, "vectorizer": vectorizer, "preprocessing": BASE_PREPROCESSING.copy(), "labels": {0: "negative", 1: "positive"}}, model_path)
            fitted_models[name] = best_model
            entry = {
                "family": "MultinomialNB" if family == "nb" else "LogisticRegression",
                "representation": representation,
                "validation_sweep": sweep,
                "selected_parameters": {parameter: best_value},
                "selected_validation_macro_f1": best_score,
                "model_file": f"models/{name}.joblib",
                "predictions_file": f"predictions/{name}.csv",
            }
            if family == "lr":
                entry["top_terms"] = {"model": name, "parameters": {parameter: best_value}, **_top_terms(best_model, vectorizer)}
            result["models"][name] = entry

    # Experimental boundary: all validation choices and ablations finish before
    # the held-out split is read. Classical training never reads its labels.
    result["preprocessing_ablation"] = _validation_ablations(records, labels, tokens)
    test_records = _read_checked(split_dir, "test")
    if {r.id for r in test_records} & {r.id for values in records.values() for r in values}:
        raise ValueError("Test IDs overlap train or validation IDs")
    test_tokens = _tokens((r.text for r in test_records), BASE_PREPROCESSING)
    test_documents = _documents(test_tokens)
    result["split_sizes"]["test"] = len(test_records)
    for representation, vectorizer in fitted_vectorizers.items():
        test = vectorizer.transform(test_documents)
        result["representations"][representation]["oov"]["test"] = token_oov(test_tokens, vectorizer.vocabulary_)
        for family in ("nb", "lr"):
            name = f"{family}_{representation}"
            _write_predictions(output / "predictions" / f"{name}.csv", test_records, fitted_models[name].predict(test))
    with (output / "experiments.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/classical"))
    args = parser.parse_args()
    result = run(args.split_dir, args.output_dir)
    print(json.dumps({name: entry["selected_parameters"] for name, entry in result["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
