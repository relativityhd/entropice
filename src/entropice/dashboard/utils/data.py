"""Data utilities for Entropice dashboard."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import antimeridian
import pandas as pd
import streamlit as st
import toml
import xarray as xr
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


def extract_embedding_features(model_state) -> xr.DataArray | None:
    """Extract embedding features from the model state.

    Args:
        model_state: The xarray Dataset containing the model state.

    Returns:
        xr.DataArray: The extracted embedding features. This DataArray has dimensions
            ('agg', 'band', 'year') corresponding to the different components of the embedding features.
            Returns None if no embedding features are found.

    """

    def _is_embedding_feature(feature: str) -> bool:
        return feature.startswith("embedding_")

    embedding_features = [f for f in model_state.feature.to_numpy() if _is_embedding_feature(f)]
    if len(embedding_features) == 0:
        return None

    # Split the single feature dimension of embedding features into separate dimensions (agg, band, year)
    embedding_feature_array = model_state.sel(feature=embedding_features)["feature_weights"]
    embedding_feature_array = embedding_feature_array.assign_coords(
        agg=("feature", [f.split("_")[1] for f in embedding_features]),
        band=("feature", [f.split("_")[2] for f in embedding_features]),
        year=("feature", [f.split("_")[3] for f in embedding_features]),
    )
    embedding_feature_array = embedding_feature_array.set_index(feature=["agg", "band", "year"]).unstack("feature")  # noqa: PD010
    return embedding_feature_array


def extract_era5_features(model_state) -> xr.DataArray | None:
    """Extract ERA5 features from the model state.

    Args:
        model_state: The xarray Dataset containing the model state.

    Returns:
        xr.DataArray: The extracted ERA5 features. This DataArray has dimensions
            ('variable', 'time') corresponding to the different components of the ERA5 features.
            Returns None if no ERA5 features are found.

    """

    def _is_era5_feature(feature: str) -> bool:
        return feature.startswith("era5_")

    def _extract_var_name(feature: str) -> str:
        parts = feature.split("_")
        # era5_variablename_timetype format
        return "_".join(parts[1:-1])

    def _extract_time_name(feature: str) -> str:
        parts = feature.split("_")
        # Last part is the time type
        return parts[-1]

    era5_features = [f for f in model_state.feature.to_numpy() if _is_era5_feature(f)]
    if len(era5_features) == 0:
        return None
    # Split the single feature dimension of era5 features into separate dimensions (variable, time)
    era5_features_array = model_state.sel(feature=era5_features)["feature_weights"]
    era5_features_array = era5_features_array.assign_coords(
        variable=("feature", [_extract_var_name(f) for f in era5_features]),
        time=("feature", [_extract_time_name(f) for f in era5_features]),
    )
    era5_features_array = era5_features_array.set_index(feature=["variable", "time"]).unstack("feature")  # noqa: PD010
    return era5_features_array


def extract_common_features(model_state) -> xr.DataArray | None:
    """Extract common features (cell_area, water_area, land_area, land_ratio, lon, lat) from the model state.

    Args:
        model_state: The xarray Dataset containing the model state.

    Returns:
        xr.DataArray: The extracted common features with a single 'feature' dimension.
            Returns None if no common features are found.

    """
    common_feature_names = ["cell_area", "water_area", "land_area", "land_ratio", "lon", "lat"]

    def _is_common_feature(feature: str) -> bool:
        return feature in common_feature_names

    common_features = [f for f in model_state.feature.to_numpy() if _is_common_feature(f)]
    if len(common_features) == 0:
        return None

    # Extract the feature weights for common features
    common_feature_array = model_state.sel(feature=common_features)["feature_weights"]
    return common_feature_array
