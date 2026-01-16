# ruff: noqa: N803, N806
"""Training with AutoGluon TabularPredictor for automated ML."""

import json
import pickle
from dataclasses import asdict, dataclass

import cyclopts
import pandas as pd
import shap
import toml
from autogluon.tabular import TabularDataset, TabularPredictor
from rich import pretty, traceback
from sklearn import set_config
from stopuhr import stopwatch

from entropice.ml.dataset import DatasetEnsemble
from entropice.ml.inference import predict_proba
from entropice.utils.paths import get_autogluon_results_dir
from entropice.utils.types import TargetDataset, Task

traceback.install()
pretty.install()

set_config(array_api_dispatch=False)

cli = cyclopts.App("entropice-autogluon")


@cyclopts.Parameter("*")
@dataclass(frozen=True, kw_only=True)
class AutoGluonSettings:
    """AutoGluon training settings."""

    task: Task = "binary"
    target: TargetDataset = "darts_v1"
    time_limit: int = 3600  # Time limit in seconds (1 hour default)
    presets: str = "best"  # AutoGluon preset: 'best', 'high', 'good', 'medium'
    eval_metric: str | None = None  # Evaluation metric, None for auto-detect
    num_bag_folds: int = 5  # Number of folds for bagging
    num_bag_sets: int = 1  # Number of bagging sets
    num_stack_levels: int = 1  # Number of stacking levels
    num_gpus: int = 1  # Number of GPUs to use
    verbosity: int = 2  # Verbosity level (0-4)


@dataclass(frozen=True, kw_only=True)
class AutoGluonTrainingSettings(DatasetEnsemble, AutoGluonSettings):
    """Combined settings for AutoGluon training."""

    classes: list[str] | None
    problem_type: str


def _determine_problem_type_and_metric(task: Task) -> tuple[str, str]:
    """Determine AutoGluon problem type and appropriate evaluation metric.

    Args:
        task: The training task type

    Returns:
        Tuple of (problem_type, eval_metric)

    """
    if task == "binary":
        return ("binary", "balanced_accuracy")  # Good for imbalanced datasets
    elif task in ["count_regimes", "density_regimes"]:
        return ("multiclass", "f1_weighted")  # Weighted F1 for multiclass
    elif task in ["count", "density"]:
        return ("regression", "mean_absolute_error")
    else:
        raise ValueError(f"Unknown task: {task}")


@cli.default
def autogluon_train(
    dataset_ensemble: DatasetEnsemble,
    settings: AutoGluonSettings = AutoGluonSettings(),
):
    """Train models using AutoGluon TabularPredictor.

    Args:
        dataset_ensemble: Dataset ensemble configuration
        settings: AutoGluon training settings

    """
    training_data = dataset_ensemble.create_training_set(task=settings.task, target=settings.target)

    # Convert to AutoGluon TabularDataset
    train_data: pd.DataFrame = TabularDataset(training_data.to_dataframe("train"))  # ty:ignore[invalid-assignment]
    test_data: pd.DataFrame = TabularDataset(training_data.to_dataframe("test"))  # ty:ignore[invalid-assignment]

    print(f"\nTraining data: {len(train_data)} samples")
    print(f"Test data: {len(test_data)} samples")
    print(f"Features: {len(training_data.feature_names)}")
    print(f"Classes: {training_data.target_labels}")

    # Determine problem type and metric
    problem_type, default_metric = _determine_problem_type_and_metric(settings.task)
    eval_metric = settings.eval_metric or default_metric

    print(f"\n🎯 Problem type: {problem_type}")
    print(f"📈 Evaluation metric: {eval_metric}")

    # Create results directory
    results_dir = get_autogluon_results_dir(
        grid=dataset_ensemble.grid,
        level=dataset_ensemble.level,
        task=settings.task,
    )
    print(f"\n💾 Results directory: {results_dir}")

    # Initialize TabularPredictor
    print(f"\n🚀 Initializing AutoGluon TabularPredictor (preset='{settings.presets}')...")
    predictor = TabularPredictor(
        label="label",
        problem_type=problem_type,
        eval_metric=eval_metric,
        path=str(results_dir / "models"),
        verbosity=settings.verbosity,
    )

    # Train models
    print(f"\n⚡ Training models (time_limit={settings.time_limit}s, num_gpus={settings.num_gpus})...")
    with stopwatch("AutoGluon training"):
        predictor.fit(
            train_data=train_data,
            time_limit=settings.time_limit,
            presets=settings.presets,
            num_bag_folds=settings.num_bag_folds,
            num_bag_sets=settings.num_bag_sets,
            num_stack_levels=settings.num_stack_levels,
            num_gpus=settings.num_gpus,
            ag_args_fit={"num_gpus": settings.num_gpus} if settings.num_gpus > 0 else None,
        )

    # Evaluate on test data
    print("\n📊 Evaluating on test data...")
    test_score = predictor.evaluate(test_data, silent=True, detailed_report=True)
    print(f"Test {eval_metric}: {test_score[eval_metric]:.4f}")

    # Get leaderboard
    print("\n🏆 Model Leaderboard:")
    leaderboard = predictor.leaderboard(test_data, silent=True)
    print(leaderboard[["model", "score_test", "score_val", "pred_time_test", "fit_time"]].head(10))

    # Save leaderboard
    leaderboard_file = results_dir / "leaderboard.parquet"
    print(f"\n💾 Saving leaderboard to {leaderboard_file}")
    leaderboard.to_parquet(leaderboard_file)

    # Get feature importance
    print("\n🔍 Computing feature importance...")
    with stopwatch("Feature importance"):
        try:
            # Compute feature importance with reduced repeats
            feature_importance = predictor.feature_importance(
                test_data,
                num_shuffle_sets=3,
                subsample_size=min(500, len(test_data)),  # Further subsample if needed
            )
            fi_file = results_dir / "feature_importance.parquet"
            print(f"💾 Saving feature importance to {fi_file}")
            feature_importance.to_parquet(fi_file)
        except Exception as e:
            print(f"⚠️  Could not compute feature importance: {e}")

    # Compute SHAP values for the best model
    print("\n🎨 Computing SHAP values...")
    with stopwatch("SHAP computation"):
        try:
            # Use a subset of test data for SHAP (can be slow)
            shap_sample_size = min(500, len(test_data))
            test_sample = test_data.sample(n=shap_sample_size, random_state=42)

            # Get the best model name
            best_model = predictor.model_best

            # Get predictions function for SHAP
            def predict_fn(X):
                """Prediction function for SHAP."""
                df = pd.DataFrame(X, columns=training_data.feature_names)
                if problem_type == "binary":
                    # For binary, return probability of positive class
                    proba = predictor.predict_proba(df, model=best_model)
                    return proba.iloc[:, 1].to_numpy()  # ty:ignore[possibly-missing-attribute, invalid-argument-type]
                elif problem_type == "multiclass":
                    # For multiclass, return all class probabilities
                    return predictor.predict_proba(df, model=best_model).to_numpy()  # ty:ignore[possibly-missing-attribute]
                else:
                    # For regression
                    return predictor.predict(df, model=best_model).to_numpy()  # ty:ignore[possibly-missing-attribute]

            # Create SHAP explainer
            # Use a background sample (smaller is faster)
            background_size = min(100, len(train_data))
            background = train_data.drop(columns=["label"]).sample(n=background_size, random_state=42).to_numpy()

            explainer = shap.KernelExplainer(predict_fn, background)

            # Compute SHAP values
            test_sample_X = test_sample.drop(columns=["label"]).to_numpy()
            shap_values = explainer.shap_values(test_sample_X)

            # Save SHAP values
            shap_file = results_dir / "shap_values.pkl"
            print(f"💾 Saving SHAP values to {shap_file}")
            with open(shap_file, "wb") as f:
                pickle.dump(
                    {
                        "shap_values": shap_values,
                        "base_values": explainer.expected_value,
                        "data": test_sample_X,
                        "feature_names": training_data.feature_names,
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

        except Exception as e:
            print(f"⚠️  Could not compute SHAP values: {e}")
            import traceback as tb

            tb.print_exc()

    # Save training settings
    print("\n💾 Saving training settings...")
    combined_settings = AutoGluonTrainingSettings(
        **asdict(settings),
        **asdict(dataset_ensemble),
        classes=training_data.target_labels,
        problem_type=problem_type,
    )
    settings_file = results_dir / "training_settings.toml"
    with open(settings_file, "w") as f:
        toml.dump({"settings": asdict(combined_settings)}, f)

    # Save test metrics
    test_metrics_file = results_dir / "test_metrics.json"
    print(f"💾 Saving test metrics to {test_metrics_file}")
    with open(test_metrics_file, "w") as f:
        json.dump(test_score, f, indent=2)

    # Generate predictions for all cells
    print("\n🗺️  Generating predictions for all cells...")
    with stopwatch("Prediction"):
        preds = predict_proba(dataset_ensemble, model=predictor, device="cpu")
        if training_data.targets["y"].dtype == "category":
            preds["predicted"] = preds["predicted"].astype("category")
            preds["predicted"].cat.categories = training_data.targets["y"].cat.categories
        # Save predictions
        preds_file = results_dir / "predicted_probabilities.parquet"
        print(f"💾 Saving predictions to {preds_file}")
        preds.to_parquet(preds_file)

    # Print summary
    print("\n" + "=" * 80)
    print("✅ AutoGluon Training Complete!")
    print("=" * 80)
    print(f"\n📂 Results saved to: {results_dir}")
    print(f"🏆 Best model: {predictor.model_best}")
    print(f"📈 Test {eval_metric}: {test_score[eval_metric]:.4f}")
    print(f"⏱️  Total models trained: {len(leaderboard)}")

    stopwatch.summary()
    print("\nDone! 🎉")


if __name__ == "__main__":
    cli()
