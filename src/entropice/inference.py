# ruff: noqa: N806
"""Inference runs on trained models."""

from typing import Literal

import geopandas as gpd
import pandas as pd
import torch
from entropy import ESPAClassifier
from rich import pretty, traceback
from sklearn import set_config

from entropice.paths import get_train_dataset_file

traceback.install()
pretty.install()

set_config(array_api_dispatch=True)


def predict_proba(grid: Literal["hex", "healpix"], level: int, clf: ESPAClassifier, classes: list) -> gpd.GeoDataFrame:
    """Get predicted probabilities for each cell.

    Args:
        grid (Literal["hex", "healpix"]): The grid type to use.
        level (int): The grid level to use.
        clf (ESPAClassifier): The trained classifier to use for predictions.
        classes (list): List of class names.

    Returns:
        list: A list of predicted probabilities for each cell.

    """
    data = get_train_dataset_file(grid=grid, level=level)
    data = gpd.read_parquet(data)
    print(f"Predicting probabilities for {len(data)} cells...")

    # Predict in batches to avoid memory issues
    batch_size = 100_000
    preds = []
    for i in range(0, len(data), batch_size):
        batch = data.iloc[i : i + batch_size]
        cols_to_drop = ["cell_id", "geometry", "darts_has_rts"]
        cols_to_drop += [col for col in batch.columns if col.startswith("darts_")]
        X_batch = batch.drop(columns=cols_to_drop).dropna()
        cell_ids = batch.loc[X_batch.index, "cell_id"].to_numpy()
        cell_geoms = batch.loc[X_batch.index, "geometry"].to_numpy()
        X_batch = X_batch.to_numpy(dtype="float32")
        X_batch = torch.asarray(X_batch, device=0)
        batch_preds = clf.predict(X_batch).cpu().numpy()
        batch_preds = gpd.GeoDataFrame(
            {
                "cell_id": cell_ids,
                "predicted_class": [classes[i] for i in batch_preds],
                "geometry": cell_geoms,
            },
            crs="epsg:3413",
        )
        preds.append(batch_preds)
    preds = gpd.GeoDataFrame(pd.concat(preds))

    return preds
