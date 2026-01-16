"""Training of classification models training."""

import pickle
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import cyclopts
import numpy as np
import pandas as pd
import toml
import xarray as xr
from rich import pretty, traceback
from sklearn import set_config
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV
from stopuhr import stopwatch

from entropice.ml.dataset import DatasetEnsemble, SplittedArrays
from entropice.ml.inference import predict_proba
from entropice.ml.models import (
    extract_espa_feature_importance,
    extract_rf_feature_importance,
    extract_xgboost_feature_importance,
    get_model_hpo_config,
)
from entropice.utils.paths import get_cv_results_dir
from entropice.utils.types import Model, TargetDataset, Task

traceback.install()
pretty.install()


cli = cyclopts.App("entropice-training", config=cyclopts.config.Toml("training-config.toml"))  # ty:ignore[invalid-argument-type]


def _get_metrics(task: Task) -> tuple[list[str], str]:
    """Get the list of metrics for a given task."""
    if task == "binary":
        return ["accuracy", "recall", "precision", "f1", "jaccard"], "f1"
    elif task in ["count_regimes", "density_regimes"]:
        return [
            "accuracy",  # equals "f1_micro", "precision_micro", "recall_micro", "recall_weighted"
            "f1_macro",
            "f1_weighted",
            "precision_macro",
            "precision_weighted",
            "recall_macro",
            "jaccard_micro",
            "jaccard_macro",
            "jaccard_weighted",
        ], "f1_weighted"
    else:
        return [
            "neg_mean_squared_error",
            "neg_mean_absolute_error",
            "r2",
        ], "r2"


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
    "neg_mean_squared_error": mean_squared_error,
    "neg_mean_absolute_error": mean_absolute_error,
    "r2": r2_score,
}


@cyclopts.Parameter("*")
@dataclass(frozen=True, kw_only=True)
class CVSettings:
    """Cross-validation settings for model training."""

    n_iter: int = 2000
    task: Task = "binary"
    target: TargetDataset = "darts_v1"
    model: Model = "espa"


@dataclass(frozen=True, kw_only=True)
class TrainingSettings(DatasetEnsemble, CVSettings):
    """Helper Wrapper to store combined training and dataset ensemble settings."""

    param_grid: dict
    cv_splits: int
    metrics: list[str]
    classes: list[str] | None


@cli.default
def random_cv(
    dataset_ensemble: DatasetEnsemble,
    settings: CVSettings = CVSettings(),
    experiment: str | None = None,
) -> Path:
    """Perform random cross-validation on the training dataset.

    Args:
        dataset_ensemble (DatasetEnsemble): The dataset ensemble configuration.
        settings (CVSettings): The cross-validation settings.
        experiment (str | None): Optional experiment name for results directory.

    """
    # Since we use cuml and xgboost libraries, we can only enable array API for ESPA
    use_array_api = settings.model != "xgboost"
    device = "torch" if settings.model == "espa" else "cuda"
    set_config(array_api_dispatch=use_array_api)

    print("Creating training data...")
    training_data = dataset_ensemble.create_training_set(task=settings.task, target=settings.target, device=device)
    model_hpo_config = get_model_hpo_config(settings.model, settings.task)
    print(f"Using model: {settings.model} with parameters: {model_hpo_config.hp_config}")
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    metrics, refit = _get_metrics(settings.task)
    search = RandomizedSearchCV(
        model_hpo_config.model,
        model_hpo_config.search_space,
        n_iter=settings.n_iter,
        n_jobs=1,
        cv=cv,
        random_state=42,
        verbose=10,
        scoring=metrics,
        refit=refit,
    )

    print(f"Starting RandomizedSearchCV with {search.n_iter} candidates...")
    with stopwatch(f"RandomizedSearchCV fitting for {search.n_iter} candidates"):
        search.fit(
            training_data.X.train,
            # XGBoost returns it's labels as numpy arrays instead of cupy arrays
            # Thus, for the scoring to work, we need to convert them back to numpy
            training_data.y.as_numpy().train if settings.model == "xgboost" else training_data.y.train,
            **model_hpo_config.fit_params,
        )

    print("Best parameters combination found:")
    best_estimator = search.best_estimator_
    best_parameters = best_estimator.get_params()
    for param_name in sorted(model_hpo_config.hp_config.keys()):
        print(f"{param_name}: {best_parameters[param_name]}")

    test_score = search.score(
        training_data.X.test,
        training_data.y.as_numpy().test if settings.model == "xgboost" else training_data.y.test,
    )
    print(
        f"{refit.replace('_', ' ').capitalize()} of the best parameters using the inner CV"
        f" of the random search: {search.best_score_:.3f}"
    )
    print(f"{refit.replace('_', ' ').capitalize()} on test set: {test_score:.3f}")

    results_dir = get_cv_results_dir(
        experiment=experiment,
        name="random_search",
        grid=dataset_ensemble.grid,
        level=dataset_ensemble.level,
        task=settings.task,
    )

    # Store the search settings
    combined_settings = TrainingSettings(
        **asdict(settings),
        **asdict(dataset_ensemble),
        param_grid=model_hpo_config.hp_config,
        cv_splits=cv.get_n_splits(),
        metrics=metrics,
        classes=training_data.target_labels,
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

    # Compute predictions on the all sets and move them to numpy for metric computations
    y_pred = SplittedArrays(
        train=best_estimator.predict(training_data.X.train),
        test=best_estimator.predict(training_data.X.test),
    ).as_numpy()

    # Compute and StoreMetrics
    y = training_data.y.as_numpy()
    test_metrics = {metric: _metric_functions[metric](y.test, y_pred.test) for metric in metrics}
    train_metrics = {metric: _metric_functions[metric](y.train, y_pred.train) for metric in metrics}
    combined_metrics = {metric: _metric_functions[metric](y.combined, y_pred.combined) for metric in metrics}
    all_metrics = {
        "test_metrics": test_metrics,
        "train_metrics": train_metrics,
        "combined_metrics": combined_metrics,
    }
    test_metrics_file = results_dir / "metrics.toml"
    print(f"Storing test metrics to {test_metrics_file}")
    with open(test_metrics_file, "w") as f:
        toml.dump(all_metrics, f)

    # Make confusion matrices for classification taasks
    if settings.task in ["binary", "count_regimes", "density_regimes"]:
        codes = np.array(training_data.target_codes)
        cm = xr.Dataset(
            {
                "test": (("true_label", "predicted_label"), confusion_matrix(y.test, y_pred.test, labels=codes)),
                "train": (("true_label", "predicted_label"), confusion_matrix(y.train, y_pred.train, labels=codes)),
                "combined": (
                    ("true_label", "predicted_label"),
                    confusion_matrix(y.combined, y_pred.combined, labels=codes),
                ),
            },
            coords={"true_label": training_data.target_labels, "predicted_label": training_data.target_labels},
        )
        # Store the confusion matrices
        cm_file = results_dir / "confusion_matrix.nc"
        print(f"Storing confusion matrices to {cm_file}")
        cm.to_netcdf(cm_file, engine="h5netcdf")

    # Get the inner state of the best estimator
    if settings.model == "espa":
        state = extract_espa_feature_importance(best_estimator, training_data)
        state_file = results_dir / "best_estimator_state.nc"
        print(f"Storing best estimator state to {state_file}")
        state.to_netcdf(state_file, engine="h5netcdf")

    elif settings.model == "xgboost":
        state = extract_xgboost_feature_importance(best_estimator, training_data)
        state_file = results_dir / "best_estimator_state.nc"
        print(f"Storing best estimator state to {state_file}")
        state.to_netcdf(state_file, engine="h5netcdf")

    elif settings.model == "rf":
        state = extract_rf_feature_importance(best_estimator, training_data)
        state_file = results_dir / "best_estimator_state.nc"
        print(f"Storing best estimator state to {state_file}")
        state.to_netcdf(state_file, engine="h5netcdf")

    # Predict probabilities for all cells
    print("Predicting probabilities for all cells...")
    preds = predict_proba(dataset_ensemble, model=best_estimator, device=device)
    if training_data.targets["y"].dtype == "category":
        preds["predicted"] = preds["predicted"].astype("category")
        preds["predicted"] = preds["predicted"].cat.set_categories(
            training_data.targets["y"].cat.categories, ordered=True
        )
    print(f"Predicted probabilities DataFrame with {len(preds)} entries.")
    preds_file = results_dir / "predicted_probabilities.parquet"
    print(f"Storing predicted probabilities to {preds_file}")
    preds.to_parquet(preds_file)

    stopwatch.summary()
    print("Done.")
    return results_dir


if __name__ == "__main__":
    cli()
