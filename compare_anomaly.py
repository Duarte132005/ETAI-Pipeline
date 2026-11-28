import pandas as pd

from src.evaluate import corrected_paired_test


# Load the saved run results.
runs = pd.read_csv("results/runs.csv")

# The IDs from the three reports you sent.
run_ids = {
    "none": "20261128_210727",
    "isolation_forest": "20261128_211536",
    "lof": "20261128_212407",
}

fold_columns = [f"fold_{i}" for i in range(1, 6)]


def get_scores(run_id):
    row = runs.loc[runs["run"].astype(str) == run_id]

    if len(row) != 1:
        raise ValueError(
            f"Expected one row for run {run_id}, found {len(row)}."
        )

    return row.iloc[0][fold_columns].astype(float).to_numpy()


baseline = get_scores(run_ids["none"])

for method in ["isolation_forest", "lof"]:
    scores = get_scores(run_ids[method])

    result = corrected_paired_test(
        scores_a=scores,
        scores_b=baseline,
        test_train_ratio=1 / 4,  # 5-fold CV: validation / training
    )

    print(f"\n{method} versus baseline")
    print(f"Mean ROC-AUC difference: {result['mean_diff']:+.6f}")
    print(f"Folds where {method} scored higher: {result['wins']}")
    print(f"t-statistic: {result['t']:.4f}")
    print(f"p-value: {result['p_value']:.4f}")