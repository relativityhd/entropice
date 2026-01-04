"""Shared types used across the entropice codebase."""

from typing import Literal

type Grid = Literal["hex", "healpix"]
type GridLevel = Literal["hex3", "hex4", "hex5", "hex6", "healpix6", "healpix7", "healpix8", "healpix9", "healpix10"]
type TargetDataset = Literal["darts_rts", "darts_mllabels"]
type L0SourceDataset = Literal["ArcticDEM", "ERA5", "AlphaEarth"]
type L2SourceDataset = Literal["ArcticDEM", "ERA5-shoulder", "ERA5-seasonal", "ERA5-yearly", "AlphaEarth"]
type Task = Literal["binary", "count", "density"]
type Model = Literal["espa", "xgboost", "rf", "knn"]
