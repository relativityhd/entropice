# ruff: noqa: N806
"""Training dataset preparation and model training."""

from typing import Literal

import cyclopts
import geopandas as gpd
import pandas as pd
import seaborn as sns
import torch
import xarray as xr
from entropy import ESPAClassifier
from rich import pretty, traceback
from scipy.stats import loguniform, randint
from sklearn import set_config
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from stopuhr import stopwatch

from entropice.paths import (
    get_cv_results_dir,
    get_darts_rts_file,
    get_embeddings_store,
    get_era5_stores,
    get_train_dataset_file,
)

traceback.install()
pretty.install()

set_config(array_api_dispatch=True)

sns.set_theme("talk", "whitegrid")

cli = cyclopts.App()


@cli.command()
def prepare_dataset(grid: Literal["hex", "healpix"], level: int):
    """Prepare training dataset by combining DARTS RTS labels, ERA5 data, and embeddings.

    Args:
        grid (Literal["hex", "healpix"]): The grid type to use.
        level (int): The grid level to use.

    """
    rts = gpd.read_parquet(get_darts_rts_file(grid=grid, level=level))
    # Filter to coverage
    rts = rts[rts["darts_has_coverage"]]
    # Convert hex cell_id to int
    if grid == "hex":
        rts["cell_id"] = rts["cell_id"].apply(lambda x: int(x, 16))

    # Get era5 data
    era5_df = []

    shoulder_seasons = {10: "OND", 1: "JFM", 4: "AMJ", 7: "JAS"}
    seasons = {
        10: "winter",
        4: "summer",
    }
    for temporal in ["yearly", "seasonal", "shoulder"]:
        era5_store = get_era5_stores(temporal, grid=grid, level=level)
        era5 = xr.open_zarr(era5_store, consolidated=False)
        era5 = era5.sel(cell_ids=rts["cell_id"].values)

        for var in era5.data_vars:
            df = era5[var].drop_vars("spatial_ref").to_dataframe()
            if temporal == "yearly":
                df["t"] = df.index.get_level_values("time").year
            elif temporal == "seasonal":
                df["t"] = (
                    df.index.get_level_values("time")
                    .month.map(lambda x: seasons.get(x))
                    .str.cat(df.index.get_level_values("time").year.astype(str), sep="_")
                )
            elif temporal == "shoulder":
                df["t"] = (
                    df.index.get_level_values("time")
                    .month.map(lambda x: shoulder_seasons.get(x))
                    .str.cat(df.index.get_level_values("time").year.astype(str), sep="_")
                )
            df = (
                df.pivot_table(index="cell_ids", columns="t", values=var)
                .rename(columns=lambda x: f"{var}_{x}")
                .rename_axis(None, axis=1)
            )
            era5_df.append(df)
    era5_df = pd.concat(era5_df, axis=1)

    # Get embeddings data
    embs_store = get_embeddings_store(grid=grid, level=level)
    embeddings = xr.open_zarr(embs_store, consolidated=False).__xarray_dataarray_variable__
    embeddings = embeddings.sel(cell=rts["cell_id"].values)

    embeddings_df = embeddings.to_dataframe(name="value")
    embeddings_df = embeddings_df.pivot_table(index="cell", columns=["year", "agg", "band"], values="value")
    embeddings_df.columns = [f"{agg}_{band}_{year}" for year, agg, band in embeddings_df.columns]

    # Combine datasets by cell id / cell
    # TODO: use prefixes to easy split the features in analysis again
    dataset = rts.set_index("cell_id").join(era5_df).join(embeddings_df)
    print(f"Prepared dataset with {len(dataset)} samples and {len(dataset.columns)} features.")

    dataset_file = get_train_dataset_file(grid=grid, level=level)
    dataset.reset_index().to_parquet(dataset_file)


@cli.command()
def random_cv(grid: Literal["hex", "healpix"], level: int, n_iter: int = 2000):
    """Perform random cross-validation on the training dataset.

    Args:
        grid (Literal["hex", "healpix"]): The grid type to use.
        level (int): The grid level to use.
        n_iter (int, optional): Number of parameter settings that are sampled. Defaults to 2000.

    """
    data = get_train_dataset_file(grid=grid, level=level)
    data = gpd.read_parquet(data)

    cols_to_drop = ["cell_id", "geometry", "darts_has_rts"]
    cols_to_drop += [col for col in data.columns if col.startswith("darts_")]
    X_data = data.drop(columns=cols_to_drop).dropna()
    y_data = data.loc[X_data.index, "darts_has_rts"]
    X = X_data.to_numpy(dtype="float32")
    y = y_data.to_numpy(dtype="int8")
    X, y = torch.asarray(X, device=0), torch.asarray(y, device=0)
    print(f"{X.shape=}, {y.shape=}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    print(f"{X_train.shape=}, {X_test.shape=}, {y_train.shape=}, {y_test.shape=}")

    param_grid = {
        "eps_cl": loguniform(1e-3, 1e7),
        "eps_e": loguniform(1e-3, 1e7),
        "initial_K": randint(20, 400),
    }

    clf = ESPAClassifier(20, 0.1, 0.1, random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    metrics = ["accuracy", "recall", "precision", "f1", "jaccard"]  # "roc_auc" does not work on GPU
    search = RandomizedSearchCV(
        clf,
        param_grid,
        n_iter=n_iter,
        n_jobs=20,
        cv=cv,
        random_state=42,
        verbose=10,
        scoring=metrics,
        refit="f1",
    )

    print(f"Starting RandomizedSearchCV with {search.n_iter} candidates...")
    with stopwatch(f"RandomizedSearchCV fitting for {search.n_iter} candidates"):
        search.fit(X_train, y_train, max_iter=100)

    print("Best parameters combination found:")
    best_parameters = search.best_estimator_.get_params()
    for param_name in sorted(param_grid.keys()):
        print(f"{param_name}: {best_parameters[param_name]}")

    test_accuracy = search.score(X_test, y_test)
    print(f"Accuracy of the best parameters using the inner CV of the random search: {search.best_score_:.3f}")
    print(f"Accuracy on test set: {test_accuracy:.3f}")

    # Store the search results
    results = pd.DataFrame(search.cv_results_)
    # Parse the params into individual columns
    params = pd.json_normalize(results["params"])
    # Concatenate the params columns with the original DataFrame
    results = pd.concat([results.drop(columns=["params"]), params], axis=1)
    results["grid"] = grid
    results["level"] = level
    results_dir = get_cv_results_dir("random_search", grid=grid, level=level)
    results_file = results_dir / "search_results.parquet"
    print(f"Storing CV results to {results_file}")
    results.to_parquet(results_file)

    # Get the inner state of the best estimator
    best_estimator = search.best_estimator_
    # Annotate the state with xarray metadata
    features = X_data.columns.tolist()
    labels = y_data.unique().tolist()
    boxes = list(range(best_estimator.K_))
    box_centers = xr.DataArray(
        best_estimator.S_.cpu().numpy(),
        dims=["feature", "box"],
        coords={"feature": features, "box": boxes},
        name="box_centers",
        attrs={"description": "Centers of the boxes in feature space."},
    )
    box_assignments = xr.DataArray(
        best_estimator.Lambda_.cpu().numpy(),
        dims=["class", "box"],
        coords={"class": labels, "box": boxes},
        name="box_assignments",
        attrs={"description": "Assignments of samples to boxes."},
    )
    feature_weights = xr.DataArray(
        best_estimator.W_.cpu().numpy(),
        dims=["feature"],
        coords={"feature": features},
        name="feature_weights",
        attrs={"description": "Feature weights for each box."},
    )
    state = xr.Dataset(
        {
            "box_centers": box_centers,
            "box_assignments": box_assignments,
            "feature_weights": feature_weights,
        },
        attrs={
            "description": "Inner state of the best ESPAClassifier from RandomizedSearchCV.",
            "grid": grid,
            "level": level,
        },
    )
    state_file = results_dir / "best_estimator_state.nc"
    print(f"Storing best estimator state to {state_file}")
    state.to_netcdf(state_file, engine="h5netcdf")

    stopwatch.summary()
    print("Done.")


if __name__ == "__main__":
    cli()
