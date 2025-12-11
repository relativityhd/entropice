# ruff: noqa: N806
"""Training of classification models training."""

import pickle
from dataclasses import asdict, dataclass
from typing import Literal

import cyclopts
import pandas as pd
import toml
import torch
import xarray as xr
from cuml.ensemble import RandomForestClassifier
from cuml.neighbors import KNeighborsClassifier
from entropy import ESPAClassifier
from rich import pretty, traceback
from scipy.stats import loguniform, randint
from scipy.stats._distn_infrastructure import rv_continuous_frozen, rv_discrete_frozen
from sklearn import set_config
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from stopuhr import stopwatch
from xgboost import XGBClassifier

from entropice.dataset import DatasetEnsemble
from entropice.inference import predict_proba
from entropice.paths import get_cv_results_dir

traceback.install()
pretty.install()

set_config(array_api_dispatch=True)

cli = cyclopts.App("entropice-training", config=cyclopts.config.Toml("training-config.toml"))

_metrics = {
    "binary": ["accuracy", "recall", "precision", "f1", "jaccard"],
    "multiclass": [
        "accuracy",  # equals "f1_micro", "precision_micro", "recall_micro", "recall_weighted"
        "f1_macro",
        "f1_weighted",
        "precision_macro",
        "precision_weighted",
        "recall_macro",
        "jaccard_micro",
        "jaccard_macro",
        "jaccard_weighted",
    ],
}


@cyclopts.Parameter("*")
@dataclass
class CVSettings:
    n_iter: int = 2000
    robust: bool = False
    task: Literal["binary", "count", "density"] = "binary"
    model: Literal["espa", "xgboost", "rf", "knn"] = "espa"


def _create_xy_data(e: DatasetEnsemble, task: Literal["binary", "count", "density"] = "binary"):
    data = e.create()

    covcol = "dartsml_has_coverage" if e.target == "darts_mllabels" else "darts_has_coverage"
    bincol = "dartsml_has_rts" if e.target == "darts_mllabels" else "darts_has_rts"
    countcol = "dartsml_rts_count" if e.target == "darts_mllabels" else "darts_rts_count"
    densitycol = "dartsml_rts_density" if e.target == "darts_mllabels" else "darts_rts_density"

    data = data[data[covcol]].reset_index(drop=True)

    cols_to_drop = ["geometry"]
    if e.target == "darts_mllabels":
        cols_to_drop += [col for col in data.columns if col.startswith("dartsml_")]
    else:
        cols_to_drop += [col for col in data.columns if col.startswith("darts_")]
    X_data = data.drop(columns=cols_to_drop).dropna()
    if task == "binary":
        labels = ["No RTS", "RTS"]
        y_data = data.loc[X_data.index, bincol]
    elif task == "count":
        # Put into n categories (log scaled)
        y_data = data.loc[X_data.index, countcol]
        n_categories = 5
        bins = pd.qcut(y_data, q=n_categories, duplicates="drop").unique().categories
        # Change the first interval to start at 1 and add a category for 0
        bins = pd.IntervalIndex.from_tuples(
            [(-1, 0)] + [(int(interval.left), int(interval.right)) for interval in bins]
        )
        print(f"{bins=}")
        y_data = pd.cut(y_data, bins=bins)
        labels = [str(v) for v in y_data.sort_values().unique()]
        y_data = y_data.cat.codes
    elif task == "density":
        y_data = data.loc[X_data.index, densitycol]
        n_categories = 5
        bins = pd.qcut(y_data, q=n_categories, duplicates="drop").unique().categories
        print(f"{bins=}")
        y_data = pd.cut(y_data, bins=bins)
        labels = [str(v) for v in y_data.sort_values().unique()]
        y_data = y_data.cat.codes
    else:
        raise ValueError(f"Unknown task: {task}")
    return data, X_data, y_data, labels


def _create_clf(
    settings: CVSettings,
):
    if settings.model == "espa":
        if settings.task == "binary":
            param_grid = {
                "eps_cl": loguniform(1e-4, 1e1),
                "eps_e": loguniform(1e1, 1e7),
                "initial_K": randint(20, 400),
            }
        else:
            param_grid = {
                "eps_cl": loguniform(1e-11, 1e-6),
                "eps_e": loguniform(1e4, 1e8),
                "initial_K": randint(400, 800),
            }
        clf = ESPAClassifier(20, 0.1, 0.1, random_state=42, robust=settings.robust)
        fit_params = {"max_iter": 300}
    elif settings.model == "xgboost":
        param_grid = {
            "learning_rate": loguniform(1e-4, 1e-1),
            "max_depth": randint(3, 15),
            "n_estimators": randint(100, 1000),
            "subsample": loguniform(0.5, 1.0),
            "colsample_bytree": loguniform(0.5, 1.0),
        }
        clf = XGBClassifier(
            objective="multi:softprob" if settings.task != "binary" else "binary:logistic",
            eval_metric="mlogloss" if settings.task != "binary" else "logloss",
            random_state=42,
            tree_method="gpu_hist",
            device="cuda",
        )
        fit_params = {}
    elif settings.model == "rf":
        param_grid = {
            "max_depth": randint(5, 50),
            "n_estimators": randint(50, 500),
        }
        clf = RandomForestClassifier(random_state=42)
        fit_params = {}
    elif settings.model == "knn":
        param_grid = {
            "n_neighbors": randint(3, 15),
            "weights": ["uniform", "distance"],
            "algorithm": ["brute", "kd_tree", "ball_tree"],
        }
        clf = KNeighborsClassifier(random_state=42)
        fit_params = {}
    else:
        raise ValueError(f"Unknown model: {settings.model}")

    return clf, param_grid, fit_params


def _serialize_param_grid(param_grid):
    param_grid_serializable = {}
    for key, dist in param_grid.items():
        # ! Hacky, but I can't find a better way to serialize scipy distributions once they are created
        if isinstance(dist, rv_continuous_frozen):
            param_grid_serializable[key] = {
                "distribution": "loguniform",
                "low": dist.a,
                "high": dist.b,
            }
        elif isinstance(dist, rv_discrete_frozen):
            param_grid_serializable[key] = {
                "distribution": "randint",
                "low": dist.a,
                "high": dist.b,
            }
        elif isinstance(dist, list):
            param_grid_serializable[key] = dist
        else:
            raise ValueError(f"Unknown distribution type for {key}: {type(dist)}")
    return param_grid_serializable


@cli.default
def random_cv(
    dataset_ensemble: DatasetEnsemble,
    settings: CVSettings = CVSettings(),
):
    """Perform random cross-validation on the training dataset.

    Args:
        grid (Literal["hex", "healpix"]): The grid type to use.
        level (int): The grid level to use.
        n_iter (int, optional): Number of parameter settings that are sampled. Defaults to 2000.
        robust (bool, optional): Whether to use robust training. Defaults to False.
        task (Literal["binary", "count", "density"], optional): The classification task type. Defaults to "binary".

    """
    print("Creating training data...")
    _, X_data, y_data, labels = _create_xy_data(dataset_ensemble, task=settings.task)
    print(f"Using {settings.task}-class classification with {len(labels)} classes: {labels}")
    print(f"{y_data.describe()=}")
    X = X_data.to_numpy(dtype="float64")
    y = y_data.to_numpy(dtype="int8")
    X, y = torch.asarray(X, device=0), torch.asarray(y, device=0)
    print(f"{X.shape=}, {y.shape=}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"{X_train.shape=}, {X_test.shape=}, {y_train.shape=}, {y_test.shape=}")

    clf, param_grid, fit_params = _create_clf(settings)
    print(f"Using model: {settings.model} with parameters: {param_grid}")
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    metrics = _metrics["binary" if settings.task == "binary" else "multiclass"]
    search = RandomizedSearchCV(
        clf,
        param_grid,
        n_iter=settings.n_iter,
        n_jobs=8,
        cv=cv,
        random_state=42,
        verbose=10,
        scoring=metrics,
        refit="f1" if settings.task == "binary" else "f1_weighted",
    )

    print(f"Starting RandomizedSearchCV with {search.n_iter} candidates...")
    with stopwatch(f"RandomizedSearchCV fitting for {search.n_iter} candidates"):
        search.fit(X_train, y_train, **fit_params)

    print("Best parameters combination found:")
    best_parameters = search.best_estimator_.get_params()
    for param_name in sorted(param_grid.keys()):
        print(f"{param_name}: {best_parameters[param_name]}")

    test_accuracy = search.score(X_test, y_test)
    print(f"Accuracy of the best parameters using the inner CV of the random search: {search.best_score_:.3f}")
    print(f"Accuracy on test set: {test_accuracy:.3f}")

    results_dir = get_cv_results_dir(
        "random_search",
        grid=dataset_ensemble.grid,
        level=dataset_ensemble.level,
        task=settings.task,
    )

    # Store the search settings
    # First convert the param_grid distributions to a serializable format
    param_grid_serializable = _serialize_param_grid(param_grid)
    combined_settings = {
        **asdict(settings),
        **asdict(dataset_ensemble),
        "param_grid": param_grid_serializable,
        "cv_splits": cv.get_n_splits(),
        "metrics": metrics,
        "classes": labels,
    }
    settings_file = results_dir / "search_settings.toml"
    print(f"Storing search settings to {settings_file}")
    with open(settings_file, "w") as f:
        toml.dump({"settings": combined_settings}, f)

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
    results_file = results_dir / "search_results.parquet"
    print(f"Storing CV results to {results_file}")
    results.to_parquet(results_file)

    # Get the inner state of the best estimator
    if settings.model == "espa":
        best_estimator = search.best_estimator_
        # Annotate the state with xarray metadata
        features = X_data.columns.tolist()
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
            },
        )
        state_file = results_dir / "best_estimator_state.nc"
        print(f"Storing best estimator state to {state_file}")
        state.to_netcdf(state_file, engine="h5netcdf")

    # Predict probabilities for all cells
    print("Predicting probabilities for all cells...")
    preds = predict_proba(dataset_ensemble, clf=best_estimator, classes=labels)
    preds_file = results_dir / "predicted_probabilities.parquet"
    print(f"Storing predicted probabilities to {preds_file}")
    preds.to_parquet(preds_file)

    stopwatch.summary()
    print("Done.")


if __name__ == "__main__":
    cli()
