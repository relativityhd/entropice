# ruff: noqa: N806
"""Inference runs on trained models."""

import geopandas as gpd
import pandas as pd
import torch
from cuml.ensemble import RandomForestClassifier
from entropy import ESPAClassifier
from rich import pretty, traceback
from sklearn import set_config
from xgboost.sklearn import XGBClassifier

from entropice.dataset import DatasetEnsemble

traceback.install()
pretty.install()

set_config(array_api_dispatch=True)


def predict_proba(
    e: DatasetEnsemble, clf: RandomForestClassifier | ESPAClassifier | XGBClassifier, classes: list
) -> gpd.GeoDataFrame:
    """Get predicted probabilities for each cell.

    Args:
        e (DatasetEnsemble): The dataset ensemble configuration.
        clf (BaseEstimator): The trained classifier to use for predictions.
        classes (list): List of class names.

    Returns:
        list: A list of predicted probabilities for each cell.

    """
    data = e.create()
    print(f"Predicting probabilities for {len(data)} cells...")

    # Predict in batches to avoid memory issues
    batch_size = 10_000
    preds = []

    cols_to_drop = ["geometry"]
    if e.target == "darts_mllabels":
        cols_to_drop += [col for col in data.columns if col.startswith("dartsml_")]
    else:
        cols_to_drop += [col for col in data.columns if col.startswith("darts_")]
    for i in range(0, len(data), batch_size):
        batch = data.iloc[i : i + batch_size]
        X_batch = batch.drop(columns=cols_to_drop).dropna()
        cell_ids = X_batch.index.to_numpy()
        cell_geoms = batch.loc[X_batch.index, "geometry"].to_numpy()
        X_batch = X_batch.to_numpy(dtype="float64")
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
