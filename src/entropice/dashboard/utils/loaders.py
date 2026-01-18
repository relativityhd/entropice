"""Data utilities for Entropice dashboard."""

import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import antimeridian
import pandas as pd
import streamlit as st
import toml
import xarray as xr
from shapely.geometry import shape

import entropice.spatial.grids
import entropice.utils.paths
from entropice.dashboard.utils.formatters import TrainingResultDisplayInfo
from entropice.ml.dataset import DatasetEnsemble, TrainingSet
from entropice.ml.training import TrainingSettings
from entropice.utils.types import GridConfig, TargetDataset, Task, all_target_datasets, all_tasks


def _fix_hex_geometry(geom):
    """Fix hexagon geometry crossing the antimeridian."""
    try:
        return shape(antimeridian.fix_shape(geom))
    except ValueError as e:
        st.error(f"Error fixing geometry: {e}")
        return geom


@dataclass
class TrainingResult:
    """Wrapper for training result data and metadata."""

    path: Path
    experiment: str
    settings: TrainingSettings
    results: pd.DataFrame
    train_metrics: dict[str, float]
    test_metrics: dict[str, float]
    combined_metrics: dict[str, float]
    confusion_matrix: xr.Dataset | None
    created_at: float
    available_metrics: list[str]
    files: list[Path]

    @classmethod
    def from_path(cls, result_path: Path, experiment_name: str | None = None) -> "TrainingResult":
        """Load a TrainingResult from a given result directory path."""
        result_file = result_path / "search_results.parquet"
        preds_file = result_path / "predicted_probabilities.parquet"
        settings_file = result_path / "search_settings.toml"
        metrics_file = result_path / "metrics.toml"
        confusion_matrix_file = result_path / "confusion_matrix.nc"
        all_files = list(result_path.iterdir())
        if not result_file.exists():
            raise FileNotFoundError(f"Missing results file in {result_path}")
        if not settings_file.exists():
            raise FileNotFoundError(f"Missing settings file in {result_path}")
        if not preds_file.exists():
            raise FileNotFoundError(f"Missing predictions file in {result_path}")
        if not metrics_file.exists():
            raise FileNotFoundError(f"Missing metrics file in {result_path}")

        created_at = result_path.stat().st_ctime
        settings_dict = toml.load(settings_file)["settings"]

        # Handle backward compatibility: add missing fields with defaults
        if "classes" not in settings_dict:
            settings_dict["classes"] = None
        if "param_grid" not in settings_dict:
            settings_dict["param_grid"] = {}
        if "cv_splits" not in settings_dict:
            settings_dict["cv_splits"] = 5
        if "metrics" not in settings_dict:
            settings_dict["metrics"] = []

        settings = TrainingSettings(**settings_dict)
        results = pd.read_parquet(result_file)
        metrics = toml.load(metrics_file)
        if not confusion_matrix_file.exists():
            confusion_matrix = None
        else:
            confusion_matrix = xr.open_dataset(confusion_matrix_file, engine="h5netcdf")
        available_metrics = [col.replace("mean_test_", "") for col in results.columns if col.startswith("mean_test_")]

        return cls(
            path=result_path,
            experiment=experiment_name or "N/A",
            settings=settings,
            results=results,
            train_metrics=metrics["train_metrics"],
            test_metrics=metrics["test_metrics"],
            combined_metrics=metrics["combined_metrics"],
            confusion_matrix=confusion_matrix,
            created_at=created_at,
            available_metrics=available_metrics,
            files=all_files,
        )

    @property
    def display_info(self) -> TrainingResultDisplayInfo:
        """Get display information for the training result."""
        return TrainingResultDisplayInfo(
            task=self.settings.task,
            target=self.settings.target,
            model=self.settings.model,
            grid=self.settings.grid,
            level=self.settings.level,
            timestamp=datetime.fromtimestamp(self.created_at),
        )

    def load_best_model(self) -> object | None:
        """Load the best model from a training result."""
        model_file = self.path / "best_estimator_model.pkl"
        if not model_file.exists():
            return None

        try:
            with open(model_file, "rb") as f:
                model = pickle.load(f)
            return model
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None

    def load_model_state(self) -> xr.Dataset | None:
        """Load the model state from a training result."""
        state_file = self.path / "best_estimator_state.nc"
        if not state_file.exists():
            return None

        try:
            state = xr.open_dataset(state_file, engine="h5netcdf")
            return state
        except Exception as e:
            st.error(f"Error loading model state: {e}")
            return None

    def load_predictions(self) -> pd.DataFrame | None:
        """Load predictions from a training result."""
        preds_file = self.path / "predicted_probabilities.parquet"
        if not preds_file.exists():
            return None

        try:
            preds = pd.read_parquet(preds_file)
            return preds
        except Exception as e:
            st.error(f"Error loading predictions: {e}")
            return None

    def get_metric_dataframe(self) -> pd.DataFrame | None:
        """Get a DataFrame of available metrics for this training result."""
        metric_cols = [col for col in self.results.columns if col.startswith("mean_test_")]
        if not metric_cols:
            return None
        metric_data = []
        for col in metric_cols:
            metric_name = col.replace("mean_test_", "").replace("neg_", "").title()
            metrics = self.results[col]
            # Check if the metric is negative
            if col.startswith("mean_test_neg_"):
                task_multiplier = 1 if self.settings.task != "density" else 100
                task_multiplier *= -1
                metrics = metrics * task_multiplier

            metric_data.append(
                {
                    "Metric": metric_name,
                    "Best": f"{metrics.max():.4f}",
                    "Mean": f"{metrics.mean():.4f}",
                    "Std": f"{metrics.std():.4f}",
                    "Worst": f"{metrics.min():.4f}",
                }
            )

        return pd.DataFrame(metric_data)

    def _get_best_metric_name(self) -> str:
        """Get the primary metric name for a given task."""
        match self.settings.task:
            case "binary":
                return "f1"
            case "count_regimes" | "density_regimes":
                return "f1_weighted"
            case _:  # regression tasks
                return "r2"

    @staticmethod
    def to_dataframe(training_results: list["TrainingResult"]) -> pd.DataFrame:
        """Convert a list of TrainingResult objects to a DataFrame for display."""
        records = []
        for tr in training_results:
            info = tr.display_info
            best_metric_name = tr._get_best_metric_name()

            record = {
                "Experiment": tr.experiment if tr.experiment else "N/A",
                "Task": info.task,
                "Target": info.target,
                "Model": info.model,
                "Grid": GridConfig.from_grid_level((info.grid, info.level)).display_name,
                "Created At": info.timestamp.strftime("%Y-%m-%d %H:%M"),
                "Score-Metric": best_metric_name.title(),
                "Best Models Score (Train-Set)": tr.train_metrics.get(best_metric_name),
                "Best Models Score (Test-Set)": tr.test_metrics.get(best_metric_name),
                "Trials": len(tr.results),
                "Path": str(tr.path.name),
            }
            records.append(record)
        return pd.DataFrame.from_records(records)


@st.cache_data
def load_all_training_results() -> list[TrainingResult]:
    """Load all training results from the results directory."""
    results_dir = entropice.utils.paths.RESULTS_DIR
    training_results: list[TrainingResult] = []
    for result_path in results_dir.iterdir():
        if not result_path.is_dir():
            continue
        try:
            training_result = TrainingResult.from_path(result_path)
            training_results.append(training_result)
        except FileNotFoundError as e:
            is_experiment_dir = False
            for experiment_path in result_path.iterdir():
                if not experiment_path.is_dir():
                    continue
                try:
                    experiment_name = experiment_path.parent.name
                    training_result = TrainingResult.from_path(experiment_path, experiment_name)
                    training_results.append(training_result)
                    is_experiment_dir = True
                except FileNotFoundError as e2:
                    st.warning(f"Skipping incomplete training result: {e2}")
            if not is_experiment_dir:
                st.warning(f"Skipping incomplete training result: {e}")

    # Sort by creation time (most recent first)
    training_results.sort(key=lambda tr: tr.created_at, reverse=True)
    return training_results


def load_training_sets(ensemble: DatasetEnsemble) -> dict[TargetDataset, dict[Task, TrainingSet]]:
    """Load training sets for all target-task combinations in the ensemble."""
    train_data_dict: dict[TargetDataset, dict[Task, TrainingSet]] = {}
    for target in all_target_datasets:
        train_data_dict[target] = {}
        for task in all_tasks:
            train_data_dict[target][task] = ensemble.create_training_set(target=target, task=task)
    return train_data_dict
