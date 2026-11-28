import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from main import load_config
from src.data import load_data
from src.model import build_pipeline
from src.preprocessing import (
    clean_dataset,
    drop_duplicate_rows,
    split_features_target,
    split_dev_test,
)


def load_development_data(config):
    """Reproduce the development split used by main.py."""
    df = load_data(config["data"]["path"])

    df = clean_dataset(
        df,
        config["diagnostics"],
    )

    df = drop_duplicate_rows(
        df,
        config["diagnostics"].get("id_column"),
    )

    mnar_sources = config["preprocessing"].get(
        "mnar_indicator_sources",
        [],
    )

    X, y, extras = split_features_target(
        df,
        config["data"],
        mnar_sources,
    )

    X_dev, _, y_dev, _, _, _ = split_dev_test(
        X,
        y,
        extras,
        test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"],
    )

    return X_dev, y_dev


def out_of_fold_anomaly_scores(
    X,
    y,
    config,
    method,
):
    """
    Fit preprocessing and the anomaly detector on each training fold.

    Score the corresponding validation fold, so no person is scored by
    a detector that was fitted on that person's own row.
    """
    cv_config = config["cv"]
    shuffle = cv_config.get("shuffle", True)

    cv = StratifiedKFold(
        n_splits=cv_config["n_splits"],
        shuffle=shuffle,
        random_state=(
            cv_config.get("random_state")
            if shuffle
            else None
        ),
    )

    anomaly_config = dict(config.get("anomaly") or {})
    anomaly_config["method"] = method

    pipeline = build_pipeline(
        config["preprocessing"],
        config["model"],
        config.get("feature_selection") or {},
        anomaly_config=anomaly_config,
    )

    scores = np.empty(len(X), dtype=float)

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_val = X.iloc[val_idx]

        # Fit the preprocessor only on the training fold.
        prep = clone(pipeline.named_steps["prep"])
        X_train_prepared = prep.fit_transform(
            X_train,
            y_train,
        )
        X_val_prepared = prep.transform(X_val)

        # Fit the anomaly detector on the prepared training rows.
        detector = clone(pipeline.named_steps["anomaly"])
        detector.fit(X_train_prepared)

        # The anomaly transformer appends its score as the last column.
        X_val_with_score = detector.transform(X_val_prepared)
        scores[val_idx] = np.asarray(X_val_with_score)[:, -1]

        print(f"  {method}: completed fold {fold}")

    return scores


def print_group_summary(scores, y):
    """
    Select exactly the highest-scoring 5% of development rows.

    If scores tie at the boundary, their order decides which tied rows
    are included.
    """
    results = pd.DataFrame({
        "anomaly_score": scores,
        "reoffended": np.asarray(y),
    })

    n_top = int(np.ceil(len(results) * 0.05))

    # Stable sorting makes the choice reproducible for tied scores.
    results = results.sort_values(
        "anomaly_score",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)

    results["group"] = "Remaining 95%"
    results.loc[: n_top - 1, "group"] = "Top 5%"

    summary = (
        results.groupby("group", sort=False)
        .agg(
            people=("reoffended", "size"),
            reoffended=("reoffended", "sum"),
            reoffending_rate=("reoffended", "mean"),
            min_score=("anomaly_score", "min"),
            max_score=("anomaly_score", "max"),
        )
    )

    summary["reoffending_rate"] *= 100

    print(
        summary.to_string(
            formatters={
                "reoffending_rate": "{:.2f}%".format,
                "min_score": "{:.4f}".format,
                "max_score": "{:.4f}".format,
            }
        )
    )


def main():
    config = load_config()
    X_dev, y_dev = load_development_data(config)

    print(f"Development rows: {len(X_dev)}")
    print("The locked test set is not used.\n")

    for method in ["isolation_forest", "lof"]:
        print(f"\n{'=' * 50}")
        print(f"Method: {method}")
        print(f"{'=' * 50}")

        scores = out_of_fold_anomaly_scores(
            X_dev,
            y_dev,
            config,
            method,
        )

        print("\nReoffending by anomaly group:")
        print_group_summary(scores, y_dev)


if __name__ == "__main__":
    main()