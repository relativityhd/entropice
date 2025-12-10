"""Training dataset preparation and model training.

Naming conventions:

- Ensemble Dataset
  - Member-Datasets: selection based on config
- L2-Datasets: ready to use XDGGS Xarray Datasets
  - Currently implemented: embeddings (alpha-earth), ERA5-seasonal, ERA5-shoulder, ERA5-yearly, Arcticdem32m
  - All L2 Datasets can be multidimensional, but all having at least the cell_ids dimension
  - All L2 Datasets have at least one data variable
  - Dimensions of L2 Datasets are e.g. time or aggregation
"""

import hashlib
from dataclasses import dataclass, field
from typing import Literal

import geopandas as gpd
import pandas as pd
import seaborn as sns
import xarray as xr
from rich import pretty, traceback
from sklearn import set_config
from stopuhr import stopwatch

import entropice.paths

traceback.install()
pretty.install()

set_config(array_api_dispatch=True)

sns.set_theme("talk", "whitegrid")


@stopwatch.f("Get ERA5 tempus", print_kwargs=["temporal"])
def _get_era5_tempus(df: pd.DataFrame, temporal: Literal["yearly", "seasonal", "shoulder"]):
    if temporal == "yearly":
        return df.index.get_level_values("time").year
    elif temporal == "seasonal":
        seasons = {10: "winter", 4: "summer"}
        return (
            df.index.get_level_values("time")
            .month.map(lambda x: seasons.get(x))
            .str.cat(df.index.get_level_values("time").year.astype(str), sep="_")
        )
    elif temporal == "shoulder":
        shoulder_seasons = {10: "OND", 1: "JFM", 4: "AMJ", 7: "JAS"}
        return (
            df.index.get_level_values("time")
            .month.map(lambda x: shoulder_seasons.get(x))
            .str.cat(df.index.get_level_values("time").year.astype(str), sep="_")
        )


type L2Dataset = Literal["AlphaEarth", "ArcticDEM", "ERA5-yearly", "ERA5-seasonal", "ERA5-shoulder"]


@dataclass
class DatasetEnsemble:
    grid: Literal["hex", "healpix"]
    level: int
    target: Literal["darts_rts", "darts_mllabels"]
    members: list[L2Dataset]
    dimension_filters: dict[L2Dataset, dict[str, list]] = field(default_factory=dict)
    variable_filters: dict[L2Dataset, list[str]] = field(default_factory=dict)
    filter_target: str | Literal[False] = False
    add_lonlat: bool = True

    def id(self):
        return hashlib.blake2b(
            str(
                (
                    self.grid,
                    self.level,
                    self.target,
                    frozenset(self.members),
                    frozenset(
                        (member, frozenset(dim_filters.items()))
                        for member, dim_filters in self.dimension_filters.items()
                    ),
                    frozenset(
                        (member, frozenset(var_filters)) for member, var_filters in self.variable_filters.items()
                    ),
                    self.filter_target,
                    self.add_lonlat,
                )
            ).encode("utf-8"),
            digest_size=16,
        ).hexdigest()

    @stopwatch.f("Read member data", print_kwargs=["member", "lazy"])
    def _read_member(self, member: L2Dataset, targets: gpd.GeoDataFrame, lazy: bool = False) -> xr.Dataset:
        if member == "AlphaEarth":
            store = entropice.paths.get_embeddings_store(grid=self.grid, level=self.level)
        elif member in ["ERA5-yearly", "ERA5-seasonal", "ERA5-shoulder"]:
            store = entropice.paths.get_era5_stores(member.split("-")[1], grid=self.grid, level=self.level)
        elif member == "ArcticDEM":
            store = entropice.paths.get_arcticdem_stores(grid=self.grid, level=self.level)
        else:
            raise NotImplementedError(f"Member {member} not implemented.")

        ds = xr.open_zarr(store, consolidated=False)

        # Apply variable filters
        if member in self.variable_filters:
            assert isinstance(self.variable_filters[member], list) and len(self.variable_filters[member]) >= 1, (
                f"Invalid variable filter for {member=}: {self.variable_filters[member]}"
                " Variable filter values must be a list with one or more entries."
            )
            ds = ds[self.variable_filters[member]]

        # Apply dimension filters
        if member in self.dimension_filters:
            for dim, values in self.dimension_filters[member].items():
                assert isinstance(values, list) and len(values) >= 1, (
                    f"Invalid dimension filter for {dim=}: {values}"
                    " Dimension filter values must be a list with one or more entries."
                )
                ds = ds.sel({dim: values})

        # Delete all coordinates which are not in the dimension
        for coord in ds.coords:
            if coord not in ds.dims:
                ds = ds.drop_vars(coord)

        # Only load target cell ids
        intersecting_cell_ids = set(ds["cell_ids"].values).intersection(set(targets["cell_id"].values))
        ds = ds.sel(cell_ids=list(intersecting_cell_ids))

        # Actually read data into memory
        if not lazy:
            ds.load()
        return ds

    @stopwatch("Loading targets")
    def _read_target(self) -> gpd.GeoDataFrame:
        if self.target == "darts_rts":
            target_store = entropice.paths.get_darts_rts_file(grid=self.grid, level=self.level)
        elif self.target == "darts_mllabels":
            target_store = entropice.paths.get_darts_rts_file(grid=self.grid, level=self.level, labels=True)
        else:
            raise NotImplementedError(f"Target {self.target} not implemented.")
        targets = gpd.read_parquet(target_store)

        # Filter to coverage
        if self.filter_target:
            targets = targets[targets[self.filter_target]]
        # Convert hex cell_id to int
        if self.grid == "hex":
            targets["cell_id"] = targets["cell_id"].apply(lambda x: int(x, 16))

        # Add the lat / lon of the cell centers
        if self.add_lonlat:
            targets["lon"] = targets.geometry.centroid.x
            targets["lat"] = targets.geometry.centroid.y

        return targets

    @stopwatch.f("Prepare ERA5 data", print_kwargs=["temporal"])
    def _prep_era5(
        self, targets: gpd.GeoDataFrame, temporal: Literal["yearly", "seasonal", "shoulder"]
    ) -> pd.DataFrame:
        era5 = self._read_member(f"ERA5-{temporal}", targets)
        era5_df = era5.to_dataframe()
        era5_df["t"] = _get_era5_tempus(era5_df, temporal)
        if "aggregations" not in era5.dims:
            era5_df = era5_df.pivot_table(index="cell_ids", columns="t")
            era5_df.columns = [f"era5_{var}_{t}" for var, t in era5_df.columns]
        else:
            era5_df = era5_df.pivot_table(index="cell_ids", columns=["t", "aggregations"])
            era5_df.columns = [f"era5_{var}_{t}_{agg}" for var, t, agg in era5_df.columns]
        return era5_df

    @stopwatch("Prepare embeddings data")
    def _prep_embeddings(self, targets: gpd.GeoDataFrame) -> pd.DataFrame:
        embeddings = self._read_member("AlphaEarth", targets)["embeddings"]
        embeddings_df = embeddings.to_dataframe(name="value")
        embeddings_df = embeddings_df.pivot_table(index="cell_ids", columns=["year", "agg", "band"], values="value")
        embeddings_df.columns = [f"embeddings_{agg}_{band}_{year}" for year, agg, band in embeddings_df.columns]
        return embeddings_df

    @stopwatch("Prepare arcticdem data")
    def _prep_arcticdem(self, targets: gpd.GeoDataFrame) -> pd.DataFrame:
        arcticdem = self._read_member("ArcticDEM", targets)

        arcticdem_df = arcticdem.to_dataframe().pivot_table(index="cell_ids", columns="aggregations")
        arcticdem_df.columns = [f"arcticdem_{var}_{agg}" for var, agg in arcticdem_df.columns]
        return arcticdem_df

    def print_stats(self):
        targets = self._read_target()
        print(f"=== Target: {self.target}")
        print(f"\tNumber of target samples: {len(targets)}")

        n_cols = 2 if self.add_lonlat else 0  # Lat and Lon
        for member in self.members:
            ds = self._read_member(member, targets, lazy=True)
            print(f"=== Member: {member}")
            print(f"\tVariables ({len(ds.data_vars)}): {list(ds.data_vars)}")
            print(f"\tDimensions: {dict(ds.sizes)}")
            print(f"\tCoordinates: {list(ds.coords)}")
            n_cols_member = len(ds.data_vars)
            for dim in ds.sizes:
                if dim != "cell_ids":
                    n_cols_member *= ds.sizes[dim]
            print(f"\tNumber of features from member: {n_cols_member}")
            n_cols += n_cols_member
        print(f"=== Total number of features in dataset: {n_cols}")

    @stopwatch("Create dataset")
    def create(self, cache_mode: Literal["n", "o", "r"] = "r") -> pd.DataFrame:
        # n: no cache, o: overwrite cache, r: read cache if exists
        cache_file = entropice.paths.get_dataset_cache(self.id())
        if cache_mode == "r" and cache_file.exists():
            dataset = pd.read_parquet(cache_file)
            print(
                f"Loaded cached dataset from {cache_file} with {len(dataset)} samples"
                f" and {len(dataset.columns)} features."
            )
            return dataset
        targets = self._read_target()

        member_dfs = []
        for member in self.members:
            if member.startswith("ERA5"):
                member_dfs.append(self._prep_era5(targets, member.split("-")[1]))
            elif member == "AlphaEarth":
                member_dfs.append(self._prep_embeddings(targets))
            elif member == "ArcticDEM":
                member_dfs.append(self._prep_arcticdem(targets))
            else:
                raise NotImplementedError(f"Member {member} not implemented.")

        with stopwatch("Combine datasets"):
            dataset = targets.set_index("cell_id").join(member_dfs)
        print(f"Prepared dataset with {len(dataset)} samples and {len(dataset.columns)} features.")

        if cache_mode in ["o", "r"]:
            dataset.to_parquet(cache_file)
            print(f"Saved dataset to cache at {cache_file}.")
        return dataset
