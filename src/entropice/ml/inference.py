# ruff: noqa: N806
"""Inference runs on trained models."""

from typing import Literal

import cupy as cp
import geopandas as gpd
import pandas as pd
import torch
from rich import pretty, traceback
from sklearn import set_config

from entropice.ml.dataset import DatasetEnsemble
from entropice.ml.models import SupportedModel

traceback.install()
pretty.install()

set_config(array_api_dispatch=True)


def predict_proba(
    e: DatasetEnsemble,
    model: SupportedModel,
    device: Literal["cpu", "cuda", "torch"] = "cuda",
) -> gpd.GeoDataFrame:
    """Get predicted probabilities for each cell.

    Args:
        e (DatasetEnsemble): The dataset ensemble configuration.
        model: SupportedModel: The trained model to use for predictions.
        device (Literal["cpu", "cuda", "torch"]): The device to use for predictions.
            This must match with the state of the model!

    Returns:
        gpd.GeoDataFrame: A GeoDataFrame with cell_id, predicted probability, and geometry.

    """
    # Predict in batches to avoid memory issues
    batch_size = 50000
    preds = []

    grid_gdf = e.read_grid()
    for batch in e.create_inference_df(batch_size=batch_size):
        # Filter rows containing NaN values
        batch = batch.dropna(axis=0, how="any")

        # Skip empty batches (all rows had NaN values)
        if len(batch) == 0:
            continue

        cell_ids = batch.index.to_numpy()
        cell_geoms = grid_gdf.loc[batch.index, "geometry"].to_numpy()

        X_batch = batch.to_numpy(dtype="float64")
        if device == "torch":
            X_batch = torch.from_numpy(X_batch).to("cuda")
        elif device == "cuda":
            X_batch = cp.asarray(X_batch)
        batch_preds = model.predict(X_batch)
        if isinstance(batch_preds, cp.ndarray):
            batch_preds = batch_preds.get()
        elif torch.is_tensor(batch_preds):
            batch_preds = batch_preds.cpu().numpy()
        batch_preds = gpd.GeoDataFrame(
            {
                "cell_id": cell_ids,
                "predicted": batch_preds,
                "geometry": cell_geoms,
            },
        ).set_crs(grid_gdf.crs, inplace=False)
        preds.append(batch_preds)
    return gpd.GeoDataFrame(pd.concat(preds, ignore_index=True))
