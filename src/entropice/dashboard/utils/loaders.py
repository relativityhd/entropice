"""Data utilities for Entropice dashboard."""

import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import antimeridian
import geopandas as gpd
import pandas as pd
import streamlit as st
import toml
import xarray as xr
from shapely.geometry import shape

import entropice.spatial.grids
import entropice.utils.paths
from entropice.dashboard.utils.formatters import TrainingResultDisplayInfo
from entropice.ml.dataset import CategoricalTrainingDataset, DatasetEnsemble
from entropice.ml.training import TrainingSettings
from entropice.utils.types import L2SourceDataset, Task


def _fix_hex_geometry(geom):
    """Fix hexagon geometry crossing the antimeridian."""
    try:
        return shape(antimeridian.fix_shape(geom))
    except ValueError as e:
        st.error(f"Error fixing geometry: {e}")
        return geom


@dataclass
class TrainingResult:
    path: Path
    settings: TrainingSettings
    results: pd.DataFrame
    metrics: dict[str, float]
    confusion_matrix: xr.DataArray
    created_at: float
    available_metrics: list[str]

    @classmethod
    def from_path(cls, result_path: Path) -> "TrainingResult":
        """Load a TrainingResult from a given result directory path."""
        result_file = result_path / "search_results.parquet"
        preds_file = result_path / "predicted_probabilities.parquet"
        settings_file = result_path / "search_settings.toml"
        metrics_file = result_path / "test_metrics.toml"
        confusion_matrix_file = result_path / "confusion_matrix.nc"
        if not result_file.exists():
            raise FileNotFoundError(f"Missing results file in {result_path}")
        if not settings_file.exists():
            raise FileNotFoundError(f"Missing settings file in {result_path}")
        if not preds_file.exists():
            raise FileNotFoundError(f"Missing predictions file in {result_path}")
        if not metrics_file.exists():
            raise FileNotFoundError(f"Missing metrics file in {result_path}")
        if not confusion_matrix_file.exists():
            raise FileNotFoundError(f"Missing confusion matrix file in {result_path}")

        created_at = result_path.stat().st_ctime
        settings = TrainingSettings(**(toml.load(settings_file)["settings"]))
        results = pd.read_parquet(result_file)
        metrics = toml.load(metrics_file)["test_metrics"]
        confusion_matrix = xr.open_dataarray(confusion_matrix_file, engine="h5netcdf")
        available_metrics = [col.replace("mean_test_", "") for col in results.columns if col.startswith("mean_test_")]

        return cls(
            path=result_path,
            settings=settings,
            results=results,
            metrics=metrics,
            confusion_matrix=confusion_matrix,
            created_at=created_at,
            available_metrics=available_metrics,
        )

    @property
    def display_info(self) -> TrainingResultDisplayInfo:
        return TrainingResultDisplayInfo(
            task=self.settings.task,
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


@st.cache_data
def load_all_training_results() -> list[TrainingResult]:
    results_dir = entropice.utils.paths.RESULTS_DIR
    training_results: list[TrainingResult] = []
    for result_path in results_dir.iterdir():
        if not result_path.is_dir():
            continue
        try:
            training_result = TrainingResult.from_path(result_path)
        except FileNotFoundError as e:
            st.warning(f"Skipping incomplete training result: {e}")
            continue
        training_results.append(training_result)

    # Sort by creation time (most recent first)
    training_results.sort(key=lambda tr: tr.created_at, reverse=True)
    return training_results


def load_all_training_data(
    e: DatasetEnsemble,
) -> dict[Task, CategoricalTrainingDataset]:
    """Load training data for all three tasks.

    Args:
        e: DatasetEnsemble object.

    Returns:
        Dictionary with keys 'binary', 'count', 'density' and CategoricalTrainingDataset values.

    """
    dataset = e.create(filter_target_col=e.covcol)
    return {
        "binary": e._cat_and_split(dataset, "binary", device="cpu"),
        "count": e._cat_and_split(dataset, "count", device="cpu"),
        "density": e._cat_and_split(dataset, "density", device="cpu"),
    }


def load_source_data(e: DatasetEnsemble, source: L2SourceDataset) -> tuple[xr.Dataset, gpd.GeoDataFrame]:
    """Load raw data from a specific source (AlphaEarth, ArcticDEM, or ERA5).

    Args:
        e: DatasetEnsemble object.
        source: One of 'AlphaEarth', 'ArcticDEM', 'ERA5-yearly', 'ERA5-seasonal', 'ERA5-shoulder'.

    Returns:
        xarray.Dataset with the raw data for the specified source.

    """
    targets = e._read_target()

    # Load the member data lazily to get metadata
    ds = e._read_member(source, targets, lazy=False)

    return ds, targets
