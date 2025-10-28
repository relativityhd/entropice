# ruff: noqa: D103
"""Paths for entropice data storage."""

import os
from pathlib import Path
from typing import Literal

DATA_DIR = Path(os.environ.get("DATA_DIR", "data")).resolve() / "entropice"

GRIDS_DIR = DATA_DIR / "grids"
FIGURES_DIR = Path("figures")
DARTS_DIR = DATA_DIR / "darts"
ERA5_DIR = DATA_DIR / "era5"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
WATERMASK_DIR = DATA_DIR / "watermask"

GRIDS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
DARTS_DIR.mkdir(parents=True, exist_ok=True)
ERA5_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
WATERMASK_DIR.mkdir(parents=True, exist_ok=True)


watermask_file = DATA_DIR / "simplified_water_polygons.shp"

dartsl2_file = DARTS_DIR / "DARTS_NitzeEtAl_v1-2_features_2018-2023_level2.parquet"
dartsl2_cov_file = DARTS_DIR / "DARTS_NitzeEtAl_v1-2_coverage_2018-2023_level2.parquet"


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


def get_darts_rts_file(grid: Literal["hex", "healpix"], level: int) -> Path:
    gridname = _get_gridname(grid, level)
    rtsfile = DARTS_DIR / f"{gridname}_rts.parquet"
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
