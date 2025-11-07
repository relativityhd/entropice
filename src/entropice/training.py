# ruff: noqa: N806
"""Training dataset preparation and model training."""

from pathlib import Path
from typing import Literal

import cyclopts
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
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
    get_cv_results_file,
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
    era5_store = get_era5_stores("yearly", grid=grid, level=level)
    era5 = xr.open_zarr(era5_store, consolidated=False)
    era5 = era5.sel(cell_ids=rts["cell_id"].values)

    era5_df = []
    for var in era5.data_vars:
        df = era5[var].drop_vars("spatial_ref").to_dataframe()
        df["year"] = df.index.get_level_values("time").year
        df = (
            df.pivot_table(index="cell_ids", columns="year", values=var)
            .rename(columns=lambda x: f"{var}_{x}")
            .rename_axis(None, axis=1)
        )
        era5_df.append(df)
    era5_df = pd.concat(era5_df, axis=1)

    # TODO: season and shoulder data

    # Get embeddings data
    embs_store = get_embeddings_store(grid=grid, level=level)
    embeddings = xr.open_zarr(embs_store, consolidated=False).__xarray_dataarray_variable__
    embeddings = embeddings.sel(cell=rts["cell_id"].values)

    embeddings_df = embeddings.to_dataframe(name="value")
    embeddings_df = embeddings_df.pivot_table(index="cell", columns=["year", "agg", "band"], values="value")
    embeddings_df.columns = [f"{agg}_{band}_{year}" for year, agg, band in embeddings_df.columns]

    # Combine datasets by cell id / cell
    dataset = rts.set_index("cell_id").join(era5_df).join(embeddings_df)
    print(f"Prepared dataset with {len(dataset)} samples and {len(dataset.columns)} features.")

    dataset_file = get_train_dataset_file(grid=grid, level=level)
    dataset.reset_index().to_parquet(dataset_file)


@cli.command()
def random_cv(grid: Literal["hex", "healpix"], level: int):
    """Perform random cross-validation on the training dataset.

    Args:
        grid (Literal["hex", "healpix"]): The grid type to use.
        level (int): The grid level to use.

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
        n_iter=20,
        n_jobs=24,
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
    results_file = get_cv_results_file("random_search", grid=grid, level=level)
    print(f"Storing CV results to {results_file}")
    results.to_parquet(results_file)

    stopwatch.summary()
    print("Done.")

    plot_random_cv_results(results_file)


def _plot_k_binned(
    results: pd.DataFrame, target: str, *, vmin_percentile: float | None = None, vmax_percentile: float | None = None
):
    assert vmin_percentile is None or vmax_percentile is None, (
        "Only one of vmin_percentile or vmax_percentile can be set."
    )
    assert "initial_K_binned" in results.columns, "initial_K_binned column not found in results."
    assert target in results.columns, f"{target} column not found in results."
    assert "eps_e" in results.columns, "eps_e column not found in results."
    assert "eps_cl" in results.columns, "eps_cl column not found in results."

    # add a colorbar instead of the sampled legend
    cmap = sns.color_palette("ch:", as_cmap=True)
    # sufisticated normalization
    if vmin_percentile is not None:
        vmin = np.percentile(results[target], vmin_percentile)
        norm = mcolors.Normalize(vmin=vmin)
    elif vmax_percentile is not None:
        vmax = np.percentile(results[target], vmax_percentile)
        norm = mcolors.Normalize(vmax=vmax)
    else:
        norm = mcolors.Normalize()
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

    # nice col-wrap based on columns
    n_cols = results["initial_K_binned"].unique().size
    col_wrap = 5 if n_cols % 5 == 0 else (4 if n_cols % 4 == 0 else 3)

    scatter = sns.relplot(
        data=results,
        x="eps_e",
        y="eps_cl",
        hue=target,
        hue_norm=sm.norm,
        palette=cmap,
        legend=False,
        col="initial_K_binned",
        col_wrap=col_wrap,
    )

    # Apply log scale to all axes
    for ax in scatter.axes.flat:
        ax.set_xscale("log")
        ax.set_yscale("log")

    # Tight layout
    scatter.figure.tight_layout()

    # Add a shared colorbar at the bottom
    scatter.figure.subplots_adjust(bottom=0.15)  # Make room for the colorbar
    cbar_ax = scatter.figure.add_axes([0.15, 0.05, 0.7, 0.02])  # [left, bottom, width, height]
    cbar = scatter.figure.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label(target)

    return scatter


def _plot_eps_binned(results: pd.DataFrame, target: str, metric: str):
    assert "initial_K" in results.columns, "initial_K column not found in results."
    assert metric in results.columns, f"{metric} not found in results."

    if target == "eps_cl":
        hue = "eps_cl"
        col = "eps_e_binned"
    elif target == "eps_e":
        hue = "eps_e"
        col = "eps_cl_binned"
    assert hue in results.columns, f"{hue} column not found in results."
    assert col in results.columns, f"{col} column not found in results."

    return sns.relplot(results, x="initial_K", y=metric, hue=hue, col=col, col_wrap=5, hue_norm=mcolors.LogNorm())


@cli.command()
def plot_random_cv_results(file: Path):
    """Plot analysis of the results from the RandomCVSearch.

    Args:
        file (Path): The file of the results.

    """
    print(f"Plotting random CV results from {file}...")
    results = pd.read_parquet(file)
    # Bin the initial_K into 40er bins
    results["initial_K_binned"] = pd.cut(results["initial_K"], bins=range(20, 401, 40), right=False)
    # Bin the eps_cl and eps_e into logarithmic bins
    eps_cl_bins = np.logspace(-3, 7, num=10)
    eps_e_bins = np.logspace(-3, 7, num=10)
    results["eps_cl_binned"] = pd.cut(results["eps_cl"], bins=eps_cl_bins)
    results["eps_e_binned"] = pd.cut(results["eps_e"], bins=eps_e_bins)

    figdir = file.parent

    # K-Plots
    metrics = ["accuracy", "recall", "precision", "f1", "jaccard"]
    for metric in metrics:
        _plot_k_binned(
            results,
            f"mean_test_{metric}",
            vmin_percentile=50,
        ).figure.savefig(figdir / f"params3d-mean_{metric}.pdf")
        _plot_k_binned(
            results,
            f"std_test_{metric}",
            vmax_percentile=50,
        ).figure.savefig(figdir / f"params3d-std_{metric}.pdf")
        _plot_k_binned(results, f"mean_test_{metric}").figure.savefig(figdir / f"params3d-mean_{metric}-noperc.pdf")
        _plot_k_binned(results, f"std_test_{metric}").figure.savefig(figdir / f"params3d-std_{metric}-noperc.pdf")

        # eps-Plots
        _plot_eps_binned(
            results,
            "eps_cl",
            f"mean_test_{metric}",
        ).figure.savefig(figdir / f"k-eps_cl-mean_{metric}.pdf")
        _plot_eps_binned(
            results,
            "eps_e",
            f"mean_test_{metric}",
        ).figure.savefig(figdir / f"k-eps_e-mean_{metric}.pdf")

        # Close all figures
        plt.close("all")
    print("Done.")


if __name__ == "__main__":
    cli()
