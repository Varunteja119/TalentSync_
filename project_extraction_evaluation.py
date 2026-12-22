"""Measure project extraction on the labelled synthetic regression layouts.

Usage: python project_extraction_evaluation.py [--baseline-file /path/to/old/utils.py]
These are development regression examples, not an unseen test set.
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

from utils import extract_projects

sys.path.insert(0, str(Path(__file__).parent / "tests"))
from test_resume_import_regression import CASES


def evaluate(extractor):
    tp = fp = fn = complete = 0
    for _, text, gold in CASES:
        actual = extractor(text)
        predicted = {p["name"]: p["description"] for p in actual}
        expected = dict(gold)
        correct = predicted.keys() & expected.keys()
        tp += len(correct)
        fp += len(actual) - len(correct)
        fn += len(expected.keys() - predicted.keys())
        for name in correct:
            if re.sub(r"\s+", " ", predicted[name]).strip() == re.sub(r"\s+", " ", expected[name]).strip():
                complete += 1
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return {
        "layouts": len(CASES), "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "title_precision": precision, "title_recall": recall,
        "title_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
        "complete_description_rate": complete / (tp + fn) if tp + fn else 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-file")
    args = parser.parse_args()
    report = {"current": evaluate(extract_projects)}
    if args.baseline_file:
        spec = importlib.util.spec_from_file_location("baseline", args.baseline_file)
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        report["baseline"] = evaluate(baseline.extract_projects)
    print(json.dumps(report, indent=2))
