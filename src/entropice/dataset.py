"""Training dataset preparation and model training."""

from typing import Literal

import cyclopts
import geopandas as gpd
import pandas as pd
import seaborn as sns
import xarray as xr
from rich import pretty, traceback
from sklearn import set_config
from stopuhr import stopwatch

from entropice.paths import (
    get_darts_rts_file,
    get_embeddings_store,
    get_era5_stores,
    get_train_dataset_file,
)

traceback.install()
pretty.install()

set_config(array_api_dispatch=True)

sns.set_theme("talk", "whitegrid")


shoulder_seasons = {10: "OND", 1: "JFM", 4: "AMJ", 7: "JAS"}
seasons = {10: "winter", 4: "summer"}


@stopwatch.f("Prepare ERA5 data", print_kwargs=["temporal"])
def _prep_era5(
    rts: gpd.GeoDataFrame,
    temporal: Literal["yearly", "seasonal", "shoulder"],
    grid: Literal["hex", "healpix"],
    level: int,
) -> pd.DataFrame:
    era5_df = []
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
    era5_df = era5_df.rename(columns={col: f"era5_{col}" for col in era5_df.columns if col != "cell_id"})
    return era5_df


@stopwatch("Prepare embeddings data")
def _prep_embeddings(rts: gpd.GeoDataFrame, grid: Literal["hex", "healpix"], level: int) -> pd.DataFrame:
    embs_store = get_embeddings_store(grid=grid, level=level)
    embeddings = xr.open_zarr(embs_store, consolidated=False).__xarray_dataarray_variable__
    embeddings = embeddings.sel(cell=rts["cell_id"].values)

    embeddings_df = embeddings.to_dataframe(name="value")
    embeddings_df = embeddings_df.pivot_table(index="cell", columns=["year", "agg", "band"], values="value")
    embeddings_df.columns = [f"{agg}_{band}_{year}" for year, agg, band in embeddings_df.columns]

    embeddings_df = embeddings_df.rename(
        columns={col: f"embeddings_{col}" for col in embeddings_df.columns if col != "cell_id"}
    )
    return embeddings_df


def prepare_dataset(grid: Literal["hex", "healpix"], level: int, filter_target: bool = False):
    """Prepare training dataset by combining DARTS RTS labels, ERA5 data, and embeddings.

    Args:
        grid (Literal["hex", "healpix"]): The grid type to use.
        level (int): The grid level to use.

    """
    rts = gpd.read_parquet(get_darts_rts_file(grid=grid, level=level))
    # Filter to coverage
    if filter_target:
        rts = rts[rts["darts_has_coverage"]]
    # Convert hex cell_id to int
    if grid == "hex":
        rts["cell_id"] = rts["cell_id"].apply(lambda x: int(x, 16))

    # Add the lat / lon of the cell centers
    rts["lon"] = rts.geometry.centroid.x
    rts["lat"] = rts.geometry.centroid.y

    # Get era5 data
    era5_yearly = _prep_era5(rts, "yearly", grid, level)
    era5_seasonal = _prep_era5(rts, "seasonal", grid, level)
    era5_shoulder = _prep_era5(rts, "shoulder", grid, level)

    # Get embeddings data
    embeddings = _prep_embeddings(rts, grid, level)

    # Combine datasets by cell id / cell
    with stopwatch("Combine datasets"):
        dataset = rts.set_index("cell_id").join(era5_yearly).join(era5_seasonal).join(era5_shoulder).join(embeddings)
    print(f"Prepared dataset with {len(dataset)} samples and {len(dataset.columns)} features.")

    dataset_file = get_train_dataset_file(grid=grid, level=level)
    dataset.reset_index().to_parquet(dataset_file)


def main():
    cyclopts.run(prepare_dataset)


if __name__ == "__main__":
    main()
