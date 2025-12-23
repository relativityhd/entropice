# ruff: noqa: D103
"""Paths for entropice data storage."""

import datetime
import os
from pathlib import Path
from typing import Literal

DATA_DIR = (
    Path(os.environ.get("FAST_DATA_DIR", None) or os.environ.get("DATA_DIR", None) or "data").resolve() / "entropice"
)
# DATA_DIR = Path("/raid/scratch/tohoel001/data/entropice")  # Temporary hardcoding for FAST cluster

GRIDS_DIR = DATA_DIR / "grids"
FIGURES_DIR = Path("figures")
RTS_DIR = DATA_DIR / "darts-rts"
RTS_LABELS_DIR = DATA_DIR / "darts-rts-mllabels"
ERA5_DIR = DATA_DIR / "era5"
ARCTICDEM_DIR = DATA_DIR / "arcticdem"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
WATERMASK_DIR = DATA_DIR / "watermask"
TRAINING_DIR = DATA_DIR / "training"
DATASET_ENSEMBLES_DIR = DATA_DIR / "dataset_ensembles"
RESULTS_DIR = DATA_DIR / "results"

GRIDS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RTS_DIR.mkdir(parents=True, exist_ok=True)
ERA5_DIR.mkdir(parents=True, exist_ok=True)
ARCTICDEM_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
WATERMASK_DIR.mkdir(parents=True, exist_ok=True)
TRAINING_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATASET_ENSEMBLES_DIR.mkdir(parents=True, exist_ok=True)


watermask_file = WATERMASK_DIR / "simplified_water_polygons.shp"

dartsl2_file = RTS_DIR / "DARTS_NitzeEtAl_v1-2_features_2018-2023_level2.parquet"
dartsl2_cov_file = RTS_DIR / "DARTS_NitzeEtAl_v1-2_coverage_2018-2023_level2.parquet"
darts_ml_training_labels_repo = RTS_LABELS_DIR / "ML_training_labels" / "retrogressive_thaw_slumps"


def _get_gridname(grid: Literal["hex", "healpix"], level: int) -> str:
    return f"permafrost_{grid}{level}"


def get_grid_file(grid: Literal["hex", "healpix"], level: int) -> Path:
    gridname = _get_gridname(grid, level)
    gridfile = GRIDS_DIR / f"{gridname}_grid.parquet"
    return gridfile


def get_grid_viz_file(grid: Literal["hex", "healpix"], level: int) -> Path:
    gridname = _get_gridname(grid, level)
    vizfile = FIGURES_DIR / f"{gridname}_grid.png"
    return vizfile


def get_darts_rts_file(grid: Literal["hex", "healpix"], level: int, labels: bool = False) -> Path:
    gridname = _get_gridname(grid, level)
    if labels:
        rtsfile = RTS_LABELS_DIR / f"{gridname}_darts-mllabels.parquet"
    else:
        rtsfile = RTS_DIR / f"{gridname}_darts.parquet"
    return rtsfile


def get_annual_embeddings_file(grid: Literal["hex", "healpix"], level: int, year: int) -> Path:
    gridname = _get_gridname(grid, level)
    embfile = EMBEDDINGS_DIR / f"{gridname}_embeddings-{year}.parquet"
    return embfile


def get_embeddings_store(grid: Literal["hex", "healpix"], level: int) -> Path:
    gridname = _get_gridname(grid, level)
    embstore = EMBEDDINGS_DIR / f"{gridname}_embeddings.zarr"
    return embstore


def get_era5_stores(
    agg: Literal["daily", "monthly", "summer", "winter", "yearly", "seasonal", "shoulder"] = "daily",
    grid: Literal["hex", "healpix"] | None = None,
    level: int | None = None,
):
    if grid is None or level is None:
        (ERA5_DIR / "intermediate").mkdir(parents=True, exist_ok=True)
        return ERA5_DIR / "intermediate" / f"{agg}_climate.zarr"

    gridname = _get_gridname(grid, level)
    aligned_path = ERA5_DIR / f"{gridname}_{agg}_climate.zarr"
    return aligned_path


def get_arcticdem_stores(
    grid: Literal["hex", "healpix"] | None = None,
    level: int | None = None,
):
    if grid is None or level is None:
        return DATA_DIR / "arcticdem32m.icechunk.zarr"
    gridname = _get_gridname(grid, level)
    aligned_path = ARCTICDEM_DIR / f"{gridname}_dem.zarr"
    return aligned_path


def get_train_dataset_file(grid: Literal["hex", "healpix"], level: int) -> Path:
    gridname = _get_gridname(grid, level)
    dataset_file = TRAINING_DIR / f"{gridname}_train_dataset.parquet"
    return dataset_file


def get_dataset_cache(eid: str, subset: str | None = None, batch: tuple[int, int] | None = None) -> Path:
    if batch is not None:
        eid = f"{eid}_batch{batch[0]}-{batch[1]}"
    if subset is None:
        cache_file = DATASET_ENSEMBLES_DIR / f"{eid}_dataset.parquet"
    else:
        cache_file = DATASET_ENSEMBLES_DIR / f"{eid}_{subset}_dataset.parquet"
    return cache_file


def get_cv_results_dir(
    name: str,
    grid: Literal["hex", "healpix"],
    level: int,
    task: Literal["binary", "count", "density"],
) -> Path:
    gridname = _get_gridname(grid, level)
    now = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    results_dir = RESULTS_DIR / f"{gridname}_{name}_cv{now}_{task}"
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir
