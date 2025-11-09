# ruff: noqa: N806
"""Training dataset preparation and model training."""

import pickle
from typing import Literal

import cyclopts
import geopandas as gpd
import pandas as pd
import toml
import torch
import xarray as xr
from entropy import ESPAClassifier
from rich import pretty, traceback
from scipy.stats import loguniform, randint
from sklearn import set_config
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from stopuhr import stopwatch

from entropice.inference import predict_proba
from entropice.paths import (
    get_cv_results_dir,
    get_train_dataset_file,
)

traceback.install()
pretty.install()

set_config(array_api_dispatch=True)


def random_cv(grid: Literal["hex", "healpix"], level: int, n_iter: int = 2000, robust: bool = False):
    """Perform random cross-validation on the training dataset.

    Args:
        grid (Literal["hex", "healpix"]): The grid type to use.
        level (int): The grid level to use.
        n_iter (int, optional): Number of parameter settings that are sampled. Defaults to 2000.
        robust (bool, optional): Whether to use robust training. Defaults to False.

    """
    data = get_train_dataset_file(grid=grid, level=level)
    data = gpd.read_parquet(data)
    data = data[data["darts_has_coverage"]]

    cols_to_drop = ["cell_id", "geometry", "darts_has_rts"]
    cols_to_drop += [col for col in data.columns if col.startswith("darts_")]
    X_data = data.drop(columns=cols_to_drop).dropna()
    y_data = data.loc[X_data.index, "darts_has_rts"]
    X = X_data.to_numpy(dtype="float32")
    y = y_data.to_numpy(dtype="int8")
    X, y = torch.asarray(X, device=0), torch.asarray(y, device=0)
    print(f"{X.shape=}, {y.shape=}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    print(f"{X_train.shape=}, {X_test.shape=}, {y_train.shape=}, {y_test.shape=}")

    param_grid = {
        "eps_cl": loguniform(1e-3, 1e7),
        "eps_e": loguniform(1e-3, 1e7),
        "initial_K": randint(20, 400),
    }

    clf = ESPAClassifier(20, 0.1, 0.1, random_state=42, robust=robust)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    metrics = ["accuracy", "recall", "precision", "f1", "jaccard"]  # "roc_auc" does not work on GPU
    search = RandomizedSearchCV(
        clf,
        param_grid,
        n_iter=n_iter,
        n_jobs=16,
        cv=cv,
        random_state=42,
        verbose=3,
        scoring=metrics,
        refit="f1",
    )

    print(f"Starting RandomizedSearchCV with {search.n_iter} candidates...")
    with stopwatch(f"RandomizedSearchCV fitting for {search.n_iter} candidates"):
        search.fit(X_train, y_train, max_iter=100)

    print("Best parameters combination found:")
    best_parameters = search.best_estimator_.get_params()
    for param_name in sorted(param_grid.keys()):
        print(f"{param_name}: {best_parameters[param_name]}")

    test_accuracy = search.score(X_test, y_test)
    print(f"Accuracy of the best parameters using the inner CV of the random search: {search.best_score_:.3f}")
    print(f"Accuracy on test set: {test_accuracy:.3f}")

    results_dir = get_cv_results_dir("random_search", grid=grid, level=level)

    # Store the search settings
    settings = {
        "grid": grid,
        "level": level,
        "random_state": 42,
        "n_iter": n_iter,
        "param_grid": {
            "eps_cl": {
                "distribution": "loguniform",
                "low": param_grid["eps_cl"].a,
                "high": param_grid["eps_cl"].b,
            },
            "eps_e": {
                "distribution": "loguniform",
                "low": param_grid["eps_e"].a,
                "high": param_grid["eps_e"].b,
            },
            "initial_K": {
                "distribution": "randint",
                "low": param_grid["initial_K"].a,
                "high": param_grid["initial_K"].b,
            },
        },
        "cv_splits": cv.get_n_splits(),
        "metrics": metrics,
        "classes": ["No RTS", "RTS"],
    }
    settings_file = results_dir / "search_settings.toml"
    print(f"Storing search settings to {settings_file}")
    with open(settings_file, "w") as f:
        toml.dump({"settings": settings}, f)

    # Store the best estimator model
    best_model_file = results_dir / "best_estimator_model.pkl"
    print(f"Storing best estimator model to {best_model_file}")
    with open(best_model_file, "wb") as f:
        pickle.dump(search.best_estimator_, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Store the search results
    results = pd.DataFrame(search.cv_results_)
    # Parse the params into individual columns
    params = pd.json_normalize(results["params"])
    # Concatenate the params columns with the original DataFrame
    results = pd.concat([results.drop(columns=["params"]), params], axis=1)
    results["grid"] = grid
    results["level"] = level
    results_file = results_dir / "search_results.parquet"
    print(f"Storing CV results to {results_file}")
    results.to_parquet(results_file)

    # Get the inner state of the best estimator
    best_estimator = search.best_estimator_
    # Annotate the state with xarray metadata
    features = X_data.columns.tolist()
    labels = y_data.unique().tolist()
    boxes = list(range(best_estimator.K_))
    box_centers = xr.DataArray(
        best_estimator.S_.cpu().numpy(),
        dims=["feature", "box"],
        coords={"feature": features, "box": boxes},
        name="box_centers",
        attrs={"description": "Centers of the boxes in feature space."},
    )
    box_assignments = xr.DataArray(
        best_estimator.Lambda_.cpu().numpy(),
        dims=["class", "box"],
        coords={"class": labels, "box": boxes},
        name="box_assignments",
        attrs={"description": "Assignments of samples to boxes."},
    )
    feature_weights = xr.DataArray(
        best_estimator.W_.cpu().numpy(),
        dims=["feature"],
        coords={"feature": features},
        name="feature_weights",
        attrs={"description": "Feature weights for each box."},
    )
    state = xr.Dataset(
        {
            "box_centers": box_centers,
            "box_assignments": box_assignments,
            "feature_weights": feature_weights,
        },
        attrs={
            "description": "Inner state of the best ESPAClassifier from RandomizedSearchCV.",
            "grid": grid,
            "level": level,
        },
    )
    state_file = results_dir / "best_estimator_state.nc"
    print(f"Storing best estimator state to {state_file}")
    state.to_netcdf(state_file, engine="h5netcdf")

    # Predict probabilities for all cells
    print("Predicting probabilities for all cells...")
    preds = predict_proba(grid=grid, level=level, clf=best_estimator, classes=settings["classes"])
    preds_file = results_dir / "predicted_probabilities.parquet"
    print(f"Storing predicted probabilities to {preds_file}")
    preds.to_parquet(preds_file)

    stopwatch.summary()
    print("Done.")


def main():
    cyclopts.run(random_cv)


if __name__ == "__main__":
    main()
