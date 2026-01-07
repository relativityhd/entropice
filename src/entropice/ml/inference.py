# ruff: noqa: N806
"""Inference runs on trained models."""

import cupy as cp
import geopandas as gpd
import pandas as pd
import torch
from cuml.ensemble import RandomForestClassifier
from entropy import ESPAClassifier
from rich import pretty, traceback
from sklearn import set_config
from xgboost.sklearn import XGBClassifier

from entropice.ml.dataset import DatasetEnsemble

traceback.install()
pretty.install()

set_config(array_api_dispatch=True)


def predict_proba(
    e: DatasetEnsemble,
    clf: RandomForestClassifier | ESPAClassifier | XGBClassifier,
    classes: list,
) -> gpd.GeoDataFrame:
    """Get predicted probabilities for each cell.

    Args:
        e (DatasetEnsemble): The dataset ensemble configuration.
        clf (BaseEstimator): The trained classifier to use for predictions.
        classes (list): List of class names.

    Returns:
        list: A list of predicted probabilities for each cell.

    """
    # Predict in batches to avoid memory issues
    batch_size = 10000
    preds = []

    for batch in e.create_batches(batch_size=batch_size):
        cols_to_drop = ["geometry"]
        if e.target == "darts_mllabels":
            cols_to_drop += [col for col in batch.columns if col.startswith("dartsml_")]
        else:
            cols_to_drop += [col for col in batch.columns if col.startswith("darts_")]
        X_batch = batch.drop(columns=cols_to_drop).dropna()

        # Skip empty batches (all rows had NaN values)
        if len(X_batch) == 0:
            continue

        cell_ids = X_batch.index.to_numpy()
        cell_geoms = batch.loc[X_batch.index, "geometry"].to_numpy()
        X_batch = X_batch.to_numpy(dtype="float64")
        X_batch = torch.asarray(X_batch, device=0)
        batch_preds = clf.predict(X_batch)
        if isinstance(batch_preds, cp.ndarray):
            batch_preds = batch_preds.get()
        elif torch.is_tensor(batch_preds):
            batch_preds = batch_preds.cpu().numpy()
        batch_preds = gpd.GeoDataFrame(
            {
                "cell_id": cell_ids,
                "predicted_class": [classes[i] for i in batch_preds],
                "geometry": cell_geoms,
            },
        ).set_crs(epsg=3413, inplace=False)
        preds.append(batch_preds)
    return gpd.GeoDataFrame(pd.concat(preds, ignore_index=True))
