"""Data utilities for Entropice dashboard."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import antimeridian
import pandas as pd
import streamlit as st
import toml
from shapely.geometry import shape

import entropice.paths
from entropice.dataset import CategoricalTrainingDataset, DatasetEnsemble


@dataclass
class TrainingResult:
    """Simple wrapper of training result data."""

    name: str
    path: Path
    settings: dict
    results: pd.DataFrame
    created_at: float

    @classmethod
    def from_path(cls, result_path: Path) -> "TrainingResult":
        """Load a TrainingResult from a given result directory path."""
        result_file = result_path / "search_results.parquet"
        state_file = result_path / "best_estimator_state.nc"
        preds_file = result_path / "predicted_probabilities.parquet"
        settings_file = result_path / "search_settings.toml"
        if not all([result_file.exists(), state_file.exists(), preds_file.exists(), settings_file.exists()]):
            raise FileNotFoundError(f"Missing required files in {result_path}")

        created_at = result_path.stat().st_ctime
        settings = toml.load(settings_file)["settings"]
        results = pd.read_parquet(result_file)

        # Name should be "task grid-level (created_at)"
        name = (
            f"**{settings.get('task', 'Unknown').capitalize()}** -"
            f" {settings.get('grid', 'Unknown').capitalize()}-{settings.get('level', 'Unknown')}"
            f" ({datetime.fromtimestamp(created_at).strftime('%Y-%m-%d %H:%M')})"
        )

        return cls(
            name=name,
            path=result_path,
            settings=settings,
            results=results,
            created_at=created_at,
        )


def _fix_hex_geometry(geom):
    """Fix hexagon geometry crossing the antimeridian."""
    try:
        return shape(antimeridian.fix_shape(geom))
    except ValueError as e:
        st.error(f"Error fixing geometry: {e}")
        return geom


@st.cache_data
def load_all_training_results() -> list[TrainingResult]:
    """Load all training results from the results directory."""
    results_dir = entropice.paths.RESULTS_DIR
    training_results: list[TrainingResult] = []
    for result_path in results_dir.iterdir():
        if not result_path.is_dir():
            continue

        try:
            training_result = TrainingResult.from_path(result_path)
            training_results.append(training_result)
        except FileNotFoundError:
            continue

    # Sort by creation time (most recent first)
    training_results.sort(key=lambda tr: tr.created_at, reverse=True)
    return training_results


@st.cache_data
def load_all_training_data(e: DatasetEnsemble) -> dict[str, CategoricalTrainingDataset]:
    """Load training data for all three tasks.

    Args:
        e: DatasetEnsemble object.

    Returns:
        Dictionary with keys 'binary', 'count', 'density' and CategoricalTrainingDataset values.

    """
    return {
        "binary": e.create_cat_training_dataset("binary"),
        "count": e.create_cat_training_dataset("count"),
        "density": e.create_cat_training_dataset("density"),
    }


@st.cache_data
def load_source_data(e: DatasetEnsemble, source: str):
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
