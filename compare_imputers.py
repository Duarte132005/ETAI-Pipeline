"""Compare the fixed-parameter CV scores printed in the Week 10 reports.

Run from the ETAI-Pipeline project folder:
    python compare_imputers.py

IMPORTANT: the reports print scores to three decimal places, so these tests
are approximate. Replace the lists with unrounded scores if available.
The tests are two-sided and their p-values are not adjusted for multiplicity.
"""

import csv
from pathlib import Path

from src.evaluate import corrected_paired_test


def main():
    # ROC-AUC from the FIRST Cross-validation table, in fold order 1 to 5.
    # These are the fixed-parameter results, before Optuna tuning.
    fold_scores = {
        "median": [0.718, 0.700, 0.727, 0.729, 0.729],
        "mean": [0.721, 0.697, 0.726, 0.728, 0.729],
        "knn": [0.718, 0.695, 0.721, 0.726, 0.728],
        "iterative": [0.721, 0.698, 0.728, 0.726, 0.734],
        "random_forest": [0.724, 0.699, 0.726, 0.728, 0.732],
    }

    # Within five-fold CV, validation/training = (1/5)/(4/5) = 0.25.
    # This refers to CV folds, independently of the locked test set.
    test_train_ratio = 0.25
    rows = []

    print("APPROXIMATE tests using scores rounded to three decimal places.")
    print("Difference = compared imputer minus median; positive favors that imputer.")
    print("Two-sided p-values, without a multiple-comparison adjustment.\n")
    print(f"{'imputer':<16} {'mean_diff':>12} {'wins':>6} {'t':>10} {'p_value':>10}")

    for name, scores in fold_scores.items():
        if name == "median":
            continue

        result = corrected_paired_test(
            scores,
            fold_scores["median"],
            test_train_ratio=test_train_ratio,
        )
        rows.append({"imputer": name, **result})
        print(
            f"{name:<16} {result['mean_diff']:>+12.6f} "
            f"{result['wins']:>6} {result['t']:>10.4f} "
            f"{result['p_value']:>10.4f}"
        )

    output = Path("results") / "imputer_comparison_approx.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["imputer", "mean_diff", "wins", "t", "p_value"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()

