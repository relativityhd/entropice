"""Training of classification models training."""

import pickle
from dataclasses import asdict, dataclass
from functools import partial

import cupy as cp
import cyclopts
import pandas as pd
import toml
import xarray as xr
from array_api_compat import get_namespace
from cuml.ensemble import RandomForestClassifier
from cuml.neighbors import KNeighborsClassifier
from entropy import ESPAClassifier
from rich import pretty, traceback
from scipy.stats import loguniform, randint
from scipy.stats._distn_infrastructure import rv_continuous_frozen, rv_discrete_frozen
from sklearn import set_config
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV
from stopuhr import stopwatch
from xgboost.sklearn import XGBClassifier

from entropice.ml.dataset import DatasetEnsemble
from entropice.ml.inference import predict_proba
from entropice.utils.paths import get_cv_results_dir
from entropice.utils.types import Model, Task

traceback.install()
pretty.install()

# Disabled array_api_dispatch to avoid namespace conflicts between NumPy and CuPy
# when using XGBoost with device="cuda"
set_config(array_api_dispatch=True)

cli = cyclopts.App("entropice-training", config=cyclopts.config.Toml("training-config.toml"))  # ty:ignore[invalid-argument-type]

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


# Compute other metrics - using predictions directly instead of re-predicting for each metric
# Use functools.partial for cleaner metric definitions with non-default parameters
_metric_functions = {
    "accuracy": accuracy_score,
    "recall": recall_score,
    "precision": precision_score,
    "f1": f1_score,
    "jaccard": jaccard_score,
    "recall_macro": partial(recall_score, average="macro"),
    "recall_weighted": partial(recall_score, average="weighted"),
    "precision_macro": partial(precision_score, average="macro"),
    "precision_weighted": partial(precision_score, average="weighted"),
    "f1_macro": partial(f1_score, average="macro"),
    "f1_weighted": partial(f1_score, average="weighted"),
    "jaccard_micro": partial(jaccard_score, average="micro"),
    "jaccard_macro": partial(jaccard_score, average="macro"),
    "jaccard_weighted": partial(jaccard_score, average="weighted"),
}


@cyclopts.Parameter("*")
@dataclass(frozen=True, kw_only=True)
class CVSettings:
    n_iter: int = 2000
    robust: bool = False
    task: Task = "binary"
    model: Model = "espa"


@dataclass(frozen=True, kw_only=True)
class TrainingSettings(DatasetEnsemble, CVSettings):
    param_grid: dict
    cv_splits: int
    metrics: list[str]
    classes: list[str]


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
            "max_depth": randint(5, 50),
            "n_estimators": randint(50, 1000),
        }
        clf = XGBClassifier(
            objective="multi:softprob" if settings.task != "binary" else "binary:logistic",
            eval_metric="mlogloss" if settings.task != "binary" else "logloss",
            random_state=42,
            tree_method="hist",
            device="gpu",  # Using CPU to avoid CuPy/NumPy namespace conflicts in sklearn metrics
        )
        fit_params = {}
    elif settings.model == "rf":
        param_grid = {
            "max_depth": randint(5, 50),
            "n_estimators": randint(50, 1000),
        }
        clf = RandomForestClassifier(random_state=42, split_criterion="entropy")
        fit_params = {}
    elif settings.model == "knn":
        param_grid = {
            "n_neighbors": randint(10, 200),
            "weights": ["uniform", "distance"],
        }
        clf = KNeighborsClassifier()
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
        grid (Grid): The grid type to use.
        level (int): The grid level to use.
        n_iter (int, optional): Number of parameter settings that are sampled. Defaults to 2000.
        robust (bool, optional): Whether to use robust training. Defaults to False.
        task (Literal["binary", "count", "density"], optional): The classification task type. Defaults to "binary".

    """
    device = "torch" if settings.model in ["espa"] else "cuda"
    print("Creating training data...")
    training_data = dataset_ensemble.create_cat_training_dataset(task=settings.task, device=device)

    clf, param_grid, fit_params = _create_clf(settings)
    print(f"Using model: {settings.model} with parameters: {param_grid}")
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    metrics = _metrics["binary" if settings.task == "binary" else "multiclass"]
    search = RandomizedSearchCV(
        clf,
        param_grid,
        n_iter=settings.n_iter,
        n_jobs=1,
        cv=cv,
        random_state=42,
        verbose=10,
        scoring=metrics,
        refit="f1" if settings.task == "binary" else "f1_weighted",
    )

    print(f"Starting RandomizedSearchCV with {search.n_iter} candidates...")
    with stopwatch(f"RandomizedSearchCV fitting for {search.n_iter} candidates"):
        y_train = (
            training_data.y.train.get()
            if settings.model == "xgboost" and isinstance(training_data.y.train, cp.ndarray)
            else training_data.y.train
        )
        search.fit(training_data.X.train, y_train, **fit_params)

    print("Best parameters combination found:")
    best_estimator = search.best_estimator_
    best_parameters = best_estimator.get_params()
    for param_name in sorted(param_grid.keys()):
        print(f"{param_name}: {best_parameters[param_name]}")

    y_test = (
        training_data.y.test.get()
        if settings.model == "xgboost" and isinstance(training_data.y.test, cp.ndarray)
        else training_data.y.test
    )
    test_accuracy = search.score(training_data.X.test, y_test)
    print(f"Accuracy of the best parameters using the inner CV of the random search: {search.best_score_:.3f}")
    print(f"Accuracy on test set: {test_accuracy:.3f}")

    # Compute predictions on the test set
    y_pred = best_estimator.predict(training_data.X.test)
    labels = list(range(len(training_data.y.labels)))
    xp = get_namespace(y_test)
    y_test = xp.as_array(y_test)
    y_pred = xp.as_array(y_pred)
    labels = xp.as_array(labels)

    test_metrics = {metric: _metric_functions[metric](y_test, y_pred) for metric in metrics}

    # Get a confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    label_names = [training_data.y.labels[i] for i in range(len(training_data.y.labels))]
    cm = xr.DataArray(
        xp.as_numpy(cm),
        dims=["true_label", "predicted_label"],
        coords={"true_label": label_names, "predicted_label": label_names},
        name="confusion_matrix",
    )

    results_dir = get_cv_results_dir(
        "random_search",
        grid=dataset_ensemble.grid,
        level=dataset_ensemble.level,
        task=settings.task,
    )

    # Store the search settings
    # First convert the param_grid distributions to a serializable format
    param_grid_serializable = _serialize_param_grid(param_grid)
    combined_settings = TrainingSettings(
        **asdict(settings),
        **asdict(dataset_ensemble),
        param_grid=param_grid_serializable,
        cv_splits=cv.get_n_splits(),
        metrics=metrics,
        classes=training_data.y.labels,
    )
    settings_file = results_dir / "search_settings.toml"
    print(f"Storing search settings to {settings_file}")
    with open(settings_file, "w") as f:
        toml.dump({"settings": asdict(combined_settings)}, f)

    # Store the best estimator model
    best_model_file = results_dir / "best_estimator_model.pkl"
    print(f"Storing best estimator model to {best_model_file}")
    with open(best_model_file, "wb") as f:
        pickle.dump(best_estimator, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Store the search results
    results = pd.DataFrame(search.cv_results_)
    # Parse the params into individual columns
    params = pd.json_normalize(results["params"])  # ty:ignore[invalid-argument-type]
    # Concatenate the params columns with the original DataFrame
    results = pd.concat([results.drop(columns=["params"]), params], axis=1)
    results_file = results_dir / "search_results.parquet"
    print(f"Storing CV results to {results_file}")
    results.to_parquet(results_file)

    # Store the test metrics
    test_metrics_file = results_dir / "test_metrics.toml"
    print(f"Storing test metrics to {test_metrics_file}")
    with open(test_metrics_file, "w") as f:
        toml.dump({"test_metrics": test_metrics}, f)

    # Store the confusion matrix
    cm_file = results_dir / "confusion_matrix.nc"
    print(f"Storing confusion matrix to {cm_file}")
    cm.to_netcdf(cm_file, engine="h5netcdf")

    # Get the inner state of the best estimator
    features = training_data.X.data.columns.tolist()

    if settings.model == "espa":
        # Annotate the state with xarray metadata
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
            coords={"class": training_data.y.labels, "box": boxes},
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

    elif settings.model == "xgboost":
        # Extract XGBoost-specific information
        # Get the underlying booster
        booster = best_estimator.get_booster()

        # Feature importance with different importance types
        # Note: get_score() returns dict with keys like 'f0', 'f1', etc. (feature indices)
        importance_weight = booster.get_score(importance_type="weight")
        importance_gain = booster.get_score(importance_type="gain")
        importance_cover = booster.get_score(importance_type="cover")
        importance_total_gain = booster.get_score(importance_type="total_gain")
        importance_total_cover = booster.get_score(importance_type="total_cover")

        # Create aligned arrays for all features (including zero-importance)
        def align_importance(importance_dict, features):
            """Align importance dict to feature list, filling missing with 0.

            XGBoost returns feature indices (f0, f1, ...) as keys, so we need to map them.
            """
            return [importance_dict.get(f"f{i}", 0.0) for i in range(len(features))]

        feature_importance_weight = xr.DataArray(
            align_importance(importance_weight, features),
            dims=["feature"],
            coords={"feature": features},
            name="feature_importance_weight",
            attrs={"description": "Number of times a feature is used to split the data across all trees."},
        )
        feature_importance_gain = xr.DataArray(
            align_importance(importance_gain, features),
            dims=["feature"],
            coords={"feature": features},
            name="feature_importance_gain",
            attrs={"description": "Average gain across all splits the feature is used in."},
        )
        feature_importance_cover = xr.DataArray(
            align_importance(importance_cover, features),
            dims=["feature"],
            coords={"feature": features},
            name="feature_importance_cover",
            attrs={"description": "Average coverage across all splits the feature is used in."},
        )
        feature_importance_total_gain = xr.DataArray(
            align_importance(importance_total_gain, features),
            dims=["feature"],
            coords={"feature": features},
            name="feature_importance_total_gain",
            attrs={"description": "Total gain across all splits the feature is used in."},
        )
        feature_importance_total_cover = xr.DataArray(
            align_importance(importance_total_cover, features),
            dims=["feature"],
            coords={"feature": features},
            name="feature_importance_total_cover",
            attrs={"description": "Total coverage across all splits the feature is used in."},
        )

        # Store tree information
        n_trees = booster.num_boosted_rounds()

        state = xr.Dataset(
            {
                "feature_importance_weight": feature_importance_weight,
                "feature_importance_gain": feature_importance_gain,
                "feature_importance_cover": feature_importance_cover,
                "feature_importance_total_gain": feature_importance_total_gain,
                "feature_importance_total_cover": feature_importance_total_cover,
            },
            attrs={
                "description": "Inner state of the best XGBClassifier from RandomizedSearchCV.",
                "n_trees": n_trees,
                "objective": str(best_estimator.objective),
            },
        )
        state_file = results_dir / "best_estimator_state.nc"
        print(f"Storing best estimator state to {state_file}")
        state.to_netcdf(state_file, engine="h5netcdf")

    elif settings.model == "rf":
        # Extract Random Forest-specific information
        # Note: cuML's RandomForestClassifier doesn't expose individual trees (estimators_)
        # like sklearn does, so we can only extract feature importances and model parameters

        # Feature importances (Gini importance)
        feature_importances = best_estimator.feature_importances_

        feature_importance = xr.DataArray(
            feature_importances,
            dims=["feature"],
            coords={"feature": features},
            name="feature_importance",
            attrs={"description": "Gini importance (impurity-based feature importance)."},
        )

        # cuML RF doesn't expose individual trees, so we store model parameters instead
        n_estimators = best_estimator.n_estimators
        max_depth = best_estimator.max_depth

        # OOB score if available
        oob_score = None
        if hasattr(best_estimator, "oob_score_") and best_estimator.oob_score:
            oob_score = float(best_estimator.oob_score_)

        # cuML RandomForest doesn't provide per-tree statistics like sklearn
        # Store what we have: feature importances and model configuration
        attrs = {
            "description": "Inner state of the best RandomForestClassifier from RandomizedSearchCV (cuML).",
            "n_estimators": int(n_estimators),
            "note": "cuML RandomForest does not expose individual tree statistics like sklearn",
        }

        # Only add optional attributes if they have values
        if max_depth is not None:
            attrs["max_depth"] = int(max_depth)
        if oob_score is not None:
            attrs["oob_score"] = oob_score

        state = xr.Dataset(
            {
                "feature_importance": feature_importance,
            },
            attrs=attrs,
        )
        state_file = results_dir / "best_estimator_state.nc"
        print(f"Storing best estimator state to {state_file}")
        state.to_netcdf(state_file, engine="h5netcdf")

    elif settings.model == "knn":
        # KNN doesn't have traditional feature importance
        # Store information about the training data and neighbors
        n_neighbors = best_estimator.n_neighbors

        # We can't extract meaningful "state" from KNN in the same way
        # but we can store metadata about the model
        state = xr.Dataset(
            attrs={
                "description": "Metadata of the best KNeighborsClassifier from RandomizedSearchCV.",
                "n_neighbors": n_neighbors,
                "weights": str(best_estimator.weights),
                "algorithm": str(best_estimator.algorithm),
                "metric": str(best_estimator.metric),
                "n_samples_fit": best_estimator.n_samples_fit_,
            },
        )
        state_file = results_dir / "best_estimator_state.nc"
        print(f"Storing best estimator metadata to {state_file}")
        state.to_netcdf(state_file, engine="h5netcdf")

    # Predict probabilities for all cells
    print("Predicting probabilities for all cells...")
    preds = predict_proba(dataset_ensemble, clf=best_estimator, classes=training_data.y.labels)
    print(f"Predicted probabilities DataFrame with {len(preds)} entries.")
    preds_file = results_dir / "predicted_probabilities.parquet"
    print(f"Storing predicted probabilities to {preds_file}")
    preds.to_parquet(preds_file)

    stopwatch.summary()
    print("Done.")


if __name__ == "__main__":
    cli()
