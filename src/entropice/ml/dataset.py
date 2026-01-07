# ruff: noqa: N806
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
import json
from collections.abc import Generator
from dataclasses import asdict, dataclass, field
from functools import cached_property
from itertools import product
from typing import Literal, TypedDict

import cupy as cp
import cyclopts
import geopandas as gpd
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import xarray as xr
from rich import pretty, traceback
from sklearn import set_config
from sklearn.model_selection import train_test_split
from stopuhr import stopwatch

import entropice.utils.paths
from entropice.utils.types import Grid, L2SourceDataset, TargetDataset, Task

traceback.install()
pretty.install()

set_config(array_api_dispatch=True)

sns.set_theme("talk", "whitegrid")


covcol: dict[TargetDataset, str] = {
    "darts_rts": "darts_has_coverage",
    "darts_mllabels": "dartsml_has_coverage",
}

taskcol: dict[Task, dict[TargetDataset, str]] = {
    "binary": {
        "darts_rts": "darts_has_rts",
        "darts_mllabels": "dartsml_has_rts",
    },
    "count": {
        "darts_rts": "darts_rts_count",
        "darts_mllabels": "dartsml_rts_count",
    },
    "density": {
        "darts_rts": "darts_rts_density",
        "darts_mllabels": "dartsml_rts_density",
    },
}


def _get_era5_tempus(df: pd.DataFrame, temporal: Literal["yearly", "seasonal", "shoulder"]):
    time_index = pd.DatetimeIndex(df.index.get_level_values("time"))
    if temporal == "yearly":
        return time_index.year
    elif temporal == "seasonal":
        seasons = {10: "winter", 4: "summer"}
        return time_index.month.map(lambda x: seasons.get(x)).str.cat(time_index.year.astype(str), sep="_")
    elif temporal == "shoulder":
        shoulder_seasons = {10: "OND", 1: "JFM", 4: "AMJ", 7: "JAS"}
        return time_index.month.map(lambda x: shoulder_seasons.get(x)).str.cat(time_index.year.astype(str), sep="_")


def bin_values(
    values: pd.Series,
    task: Literal["count", "density"],
    none_val: float = 0,
) -> pd.Series:
    """Bin values into predefined intervals for different tasks.

    First, a 'none' bin is created for values equal to `none_val` usually 0.
    Then, the remaining values are binned automatically into 5 bins, all containing roughly the same number of samples.

    Args:
        values (pd.Series): Pandas Series of numerical values to bin.
        task (Literal["count", "density"]): Task type - 'count' or 'density'.
        none_val (float, optional): Value representing 'none' or 'empty' (e.g., 0 for count). Defaults to 0.

    Returns:
        pd.Series: Pandas Series of ordered categorical binned values.

    Raises:
        ValueError: If an value is NaN.

    """
    labels_dict = {
        "count": ["None", "Very Few", "Few", "Several", "Many", "Very Many"],
        "density": [
            "Empty",
            "Very Sparse",
            "Sparse",
            "Moderate",
            "Dense",
            "Very Dense",
        ],
    }
    labels = labels_dict[task]

    if values.isna().any():
        raise ValueError("Values contain NaN")

    # Separate none values from others
    none_mask = values == none_val
    non_none_values = values[~none_mask]

    assert len(non_none_values) > 5, "Not enough non-none values to create bins."

    # Create bins without labels first to handle duplicates
    binned_non_none = pd.qcut(non_none_values, q=5, labels=False, duplicates="drop")

    # Map the bin indices to labels, using only as many labels as bins created
    n_bins = binned_non_none.max() + 1  # bins are 0-indexed
    active_labels = labels[1 : 1 + n_bins]  # Skip "None" and take n_bins labels
    binned_non_none = binned_non_none.map(dict(enumerate(active_labels))).astype("category")
    binned_non_none = binned_non_none.cat.set_categories(labels, ordered=True)

    binned = pd.Series(index=values.index, dtype="category")
    binned = binned.cat.set_categories(labels, ordered=True)
    binned.update(binned_non_none)
    binned.loc[none_mask] = labels[0]
    return binned


@dataclass(frozen=True, eq=False)
class DatasetLabels:
    binned: pd.Series
    train: torch.Tensor | np.ndarray | cp.ndarray
    test: torch.Tensor | np.ndarray | cp.ndarray
    raw_values: pd.Series

    @cached_property
    def intervals(self) -> list[tuple[float, float] | tuple[int, int]]:
        # For each category get the min and max values from raw_values
        intervals = []
        for category in self.binned.cat.categories:
            category_mask = self.binned == category
            if category_mask.sum() == 0:
                intervals.append((None, None))
            else:
                category_raw_values = self.raw_values[category_mask]
                intervals.append((category_raw_values.min(), category_raw_values.max()))
        return intervals

    @cached_property
    def labels(self) -> list[str]:
        return list(self.binned.cat.categories)


@dataclass(frozen=True, eq=False)
class DatasetInputs:
    data: pd.DataFrame
    train: torch.Tensor | np.ndarray | cp.ndarray
    test: torch.Tensor | np.ndarray | cp.ndarray


@dataclass(frozen=True)
class CategoricalTrainingDataset:
    dataset: gpd.GeoDataFrame
    X: DatasetInputs
    y: DatasetLabels
    z: pd.Series
    split: pd.Series

    def __len__(self):
        return len(self.z)


class DatasetStats(TypedDict):
    target: str
    num_target_samples: int
    members: dict[str, dict[str, object]]
    total_features: int


@cyclopts.Parameter("*")
@dataclass(frozen=True, kw_only=True)
class DatasetEnsemble:
    grid: Grid
    level: int
    target: Literal["darts_rts", "darts_mllabels"]
    members: list[L2SourceDataset] = field(
        default_factory=lambda: [
            "AlphaEarth",
            "ArcticDEM",
            "ERA5-yearly",
            "ERA5-seasonal",
            "ERA5-shoulder",
        ]
    )
    dimension_filters: dict[str, dict[str, list]] = field(default_factory=dict)
    variable_filters: dict[str, list[str]] = field(default_factory=dict)
    filter_target: str | Literal[False] = False
    add_lonlat: bool = True

    def __hash__(self):
        return int(self.id(), 16)

    def id(self):
        return hashlib.blake2b(
            json.dumps(asdict(self), sort_keys=True).encode("utf-8"),
            digest_size=16,
        ).hexdigest()

    @property
    def covcol(self) -> str:
        return covcol[self.target]

    def taskcol(self, task: Task) -> str:
        return taskcol[task][self.target]

    def _read_member(self, member: L2SourceDataset, targets: gpd.GeoDataFrame, lazy: bool = False) -> xr.Dataset:
        if member == "AlphaEarth":
            store = entropice.utils.paths.get_embeddings_store(grid=self.grid, level=self.level)
        elif member in ["ERA5-yearly", "ERA5-seasonal", "ERA5-shoulder"]:
            era5_agg: Literal["yearly", "seasonal", "shoulder"] = member.split("-")[1]  # ty:ignore[invalid-assignment]
            store = entropice.utils.paths.get_era5_stores(era5_agg, grid=self.grid, level=self.level)
        elif member == "ArcticDEM":
            store = entropice.utils.paths.get_arcticdem_stores(grid=self.grid, level=self.level)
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

    def _read_target(self) -> gpd.GeoDataFrame:
        if self.target == "darts_rts":
            target_store = entropice.utils.paths.get_darts_rts_file(grid=self.grid, level=self.level)
        elif self.target == "darts_mllabels":
            target_store = entropice.utils.paths.get_darts_rts_file(grid=self.grid, level=self.level, labels=True)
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

    def _prep_era5(
        self,
        targets: gpd.GeoDataFrame,
        temporal: Literal["yearly", "seasonal", "shoulder"],
    ) -> pd.DataFrame:
        era5 = self._read_member("ERA5-" + temporal, targets)

        if len(era5["cell_ids"]) == 0:
            # No data for these cells - create empty DataFrame with expected columns
            # Use the Dataset metadata to determine column structure
            variables = list(era5.data_vars)
            times = era5.coords["time"].to_numpy()
            time_df = pd.DataFrame({"time": times})
            time_df.index = pd.DatetimeIndex(times)
            tempus = _get_era5_tempus(time_df, temporal)
            unique_tempus = tempus.unique()

            if "aggregations" in era5.dims:
                aggs_list = era5.coords["aggregations"].to_numpy()
                expected_cols = [
                    f"era5_{var}_{t}_{agg}" for var, t, agg in product(variables, unique_tempus, aggs_list)
                ]
            else:
                expected_cols = [f"era5_{var}_{t}" for var, t in product(variables, unique_tempus)]

            return pd.DataFrame(
                index=targets["cell_id"].values,
                columns=expected_cols,
                dtype=float,
            )
        era5_df = era5.to_dataframe()
        era5_df["t"] = _get_era5_tempus(era5_df, temporal)
        if "aggregations" not in era5.dims:
            era5_df = era5_df.pivot_table(index="cell_ids", columns="t")
            era5_df.columns = [f"era5_{var}_{t}" for var, t in era5_df.columns]
        else:
            era5_df = era5_df.pivot_table(index="cell_ids", columns=["t", "aggregations"])
            era5_df.columns = [f"era5_{var}_{t}_{agg}" for var, t, agg in era5_df.columns]
        # Ensure all target cell_ids are present, fill missing with NaN
        era5_df = era5_df.reindex(targets["cell_id"].values, fill_value=np.nan)
        return era5_df

    def _prep_embeddings(self, targets: gpd.GeoDataFrame) -> pd.DataFrame:
        embeddings = self._read_member("AlphaEarth", targets)["embeddings"]

        if len(embeddings["cell_ids"]) == 0:
            # No data for these cells - create empty DataFrame with expected columns
            # Use the Dataset metadata to determine column structure
            years = embeddings.coords["year"].to_numpy()
            aggs = embeddings.coords["agg"].to_numpy()
            bands = embeddings.coords["band"].to_numpy()
            expected_cols = [f"embeddings_{agg}_{band}_{year}" for year, agg, band in product(years, aggs, bands)]
            return pd.DataFrame(
                index=targets["cell_id"].values,
                columns=expected_cols,
                dtype=float,
            )
        embeddings_df = embeddings.to_dataframe(name="value")
        embeddings_df = embeddings_df.pivot_table(index="cell_ids", columns=["year", "agg", "band"], values="value")
        embeddings_df.columns = [f"embeddings_{agg}_{band}_{year}" for year, agg, band in embeddings_df.columns]
        # Ensure all target cell_ids are present, fill missing with NaN
        embeddings_df = embeddings_df.reindex(targets["cell_id"].values, fill_value=np.nan)
        return embeddings_df

    def _prep_arcticdem(self, targets: gpd.GeoDataFrame) -> pd.DataFrame:
        arcticdem = self._read_member("ArcticDEM", targets)

        if len(arcticdem["cell_ids"]) == 0:
            # No data for these cells - create empty DataFrame with expected columns
            # Use the Dataset metadata to determine column structure
            variables = list(arcticdem.data_vars)
            aggs = arcticdem.coords["aggregations"].to_numpy()
            expected_cols = [f"arcticdem_{var}_{agg}" for var, agg in product(variables, aggs)]
            return pd.DataFrame(
                index=targets["cell_id"].values,
                columns=expected_cols,
                dtype=float,
            )
        arcticdem_df = arcticdem.to_dataframe().pivot_table(index="cell_ids", columns="aggregations")
        arcticdem_df.columns = [f"arcticdem_{var}_{agg}" for var, agg in arcticdem_df.columns]
        # Ensure all target cell_ids are present, fill missing with NaN
        arcticdem_df = arcticdem_df.reindex(targets["cell_id"].values, fill_value=np.nan)
        return arcticdem_df

    def get_stats(self) -> DatasetStats:
        """Get dataset statistics.

        Returns:
            DatasetStats: Dictionary containing target stats, member stats, and total features count.

        """
        targets = self._read_target()
        stats: DatasetStats = {
            "target": self.target,
            "num_target_samples": len(targets),
            "members": {},
            "total_features": 2 if self.add_lonlat else 0,  # Lat and Lon
        }

        for member in self.members:
            ds = self._read_member(member, targets, lazy=True)
            n_cols_member = len(ds.data_vars)
            for dim in ds.sizes:
                if dim != "cell_ids":
                    n_cols_member *= ds.sizes[dim]

            stats["members"][member] = {
                "variables": list(ds.data_vars),
                "num_variables": len(ds.data_vars),
                "dimensions": dict(ds.sizes),
                "coordinates": list(ds.coords),
                "num_features": n_cols_member,
            }
            stats["total_features"] += n_cols_member

        return stats

    def print_stats(self):
        stats = self.get_stats()
        print(f"=== Target: {stats['target']}")
        print(f"\tNumber of target samples: {stats['num_target_samples']}")

        for member, member_stats in stats["members"].items():
            print(f"=== Member: {member}")
            print(f"\tVariables ({member_stats['num_variables']}): {member_stats['variables']}")
            print(f"\tDimensions: {member_stats['dimensions']}")
            print(f"\tCoordinates: {member_stats['coordinates']}")
            print(f"\tNumber of features from member: {member_stats['num_features']}")

        print(f"=== Total number of features in dataset: {stats['total_features']}")

    def create(
        self,
        filter_target_col: str | None = None,
        cache_mode: Literal["n", "o", "r"] = "r",
    ) -> gpd.GeoDataFrame:
        # n: no cache, o: overwrite cache, r: read cache if exists
        cache_file = entropice.utils.paths.get_dataset_cache(self.id(), subset=filter_target_col)
        if cache_mode == "r" and cache_file.exists():
            with stopwatch("Loading dataset from cache"):
                dataset = gpd.read_parquet(cache_file)
            print(
                f"Loaded cached dataset from {cache_file} with {len(dataset)} samples"
                f" and {len(dataset.columns)} features."
            )
            return dataset
        with stopwatch("Reading target"):
            targets = self._read_target()
            if filter_target_col is not None:
                targets = targets.loc[targets[filter_target_col]]
        print(f"Read and filtered target dataset. ({len(targets)} samples)")
        with stopwatch("Preparing member datasets"):
            member_dfs = []
            for member in self.members:
                if member.startswith("ERA5"):
                    era5_agg: Literal["yearly", "seasonal", "shoulder"] = member.split("-")[1]  # ty:ignore[invalid-assignment]
                    member_dfs.append(self._prep_era5(targets, era5_agg))
                elif member == "AlphaEarth":
                    member_dfs.append(self._prep_embeddings(targets))
                elif member == "ArcticDEM":
                    member_dfs.append(self._prep_arcticdem(targets))
                else:
                    raise NotImplementedError(f"Member {member} not implemented.")
        print("Prepared all member datasets. Joining...")
        with stopwatch("Joining datasets"):
            dataset = targets.set_index("cell_id").join(member_dfs)
        print(f"Prepared dataset with {len(dataset)} samples and {len(dataset.columns)} features.")
        print("Joining complete.")

        if cache_mode in ["o", "r"]:
            with stopwatch("Saving dataset to cache"):
                dataset.to_parquet(cache_file)
            print(f"Saved dataset to cache at {cache_file}.")
        return dataset

    def create_batches(
        self,
        batch_size: int,
        filter_target_col: str | None = None,
        cache_mode: Literal["n", "o", "r"] = "r",
    ) -> Generator[pd.DataFrame]:
        targets = self._read_target()
        if len(targets) == 0:
            raise ValueError("No target samples found.")
        elif len(targets) < batch_size:
            yield self.create(filter_target_col=filter_target_col, cache_mode=cache_mode)
            return

        if filter_target_col is not None:
            targets = targets.loc[targets[filter_target_col]]

        for i in range(0, len(targets), batch_size):
            # n: no cache, o: overwrite cache, r: read cache if exists
            cache_file = entropice.utils.paths.get_dataset_cache(
                self.id(), subset=filter_target_col, batch=(i, i + batch_size)
            )
            if cache_mode == "r" and cache_file.exists():
                dataset = gpd.read_parquet(cache_file)
                print(
                    f"Loaded cached dataset from {cache_file} with {len(dataset)} samples"
                    f" and {len(dataset.columns)} features."
                )
                yield dataset
            else:
                targets_batch = targets.iloc[i : i + batch_size]

                member_dfs = []
                for member in self.members:
                    if member.startswith("ERA5"):
                        era5_agg: Literal["yearly", "seasonal", "shoulder"] = member.split("-")[1]  # ty:ignore[invalid-assignment]
                        member_dfs.append(self._prep_era5(targets_batch, era5_agg))
                    elif member == "AlphaEarth":
                        member_dfs.append(self._prep_embeddings(targets_batch))
                    elif member == "ArcticDEM":
                        member_dfs.append(self._prep_arcticdem(targets_batch))
                    else:
                        raise NotImplementedError(f"Member {member} not implemented.")

                dataset = targets_batch.set_index("cell_id").join(member_dfs)
                print(f"Prepared dataset with {len(dataset)} samples and {len(dataset.columns)} features.")
                if cache_mode in ["o", "r"]:
                    dataset.to_parquet(cache_file)
                    print(f"Saved dataset to cache at {cache_file}.")
                yield dataset

    def _cat_and_split(
        self,
        dataset: gpd.GeoDataFrame,
        task: Task,
        device: Literal["cpu", "cuda", "torch"],
    ) -> CategoricalTrainingDataset:
        taskcol = self.taskcol(task)

        valid_labels = dataset[taskcol].notna()

        cols_to_drop = {"geometry", taskcol, self.covcol}
        cols_to_drop |= {
            col
            for col in dataset.columns
            if col.startswith("dartsml_" if self.target == "darts_mllabels" else "darts_")
        }

        model_inputs = dataset.drop(columns=cols_to_drop)
        # Assert that no column in all-nan
        assert not model_inputs.isna().all("index").any(), "Some input columns are all NaN"
        # Get valid inputs (rows)
        valid_inputs = model_inputs.notna().all("columns")

        dataset = dataset.loc[valid_labels & valid_inputs]
        model_inputs = model_inputs.loc[valid_labels & valid_inputs]
        model_labels = dataset[taskcol]

        if task == "binary":
            binned = model_labels.map({False: "No RTS", True: "RTS"}).astype("category")
        elif task == "count":
            binned = bin_values(model_labels.astype(int), task=task)
        elif task == "density":
            binned = bin_values(model_labels, task=task)
        else:
            raise ValueError("Invalid task.")

        # Create train / test split
        train_idx, test_idx = train_test_split(dataset.index.to_numpy(), test_size=0.2, random_state=42, shuffle=True)
        split = pd.Series(index=dataset.index, dtype=object)
        split.loc[train_idx] = "train"
        split.loc[test_idx] = "test"
        split = split.astype("category")

        X_train = model_inputs.loc[train_idx].to_numpy(dtype="float64")
        X_test = model_inputs.loc[test_idx].to_numpy(dtype="float64")
        y_train = binned.loc[train_idx].cat.codes.to_numpy(dtype="int64")
        y_test = binned.loc[test_idx].cat.codes.to_numpy(dtype="int64")

        if device == "cuda":
            X_train = cp.asarray(X_train)
            X_test = cp.asarray(X_test)
            y_train = cp.asarray(y_train)
            y_test = cp.asarray(y_test)
            print(f"Using CUDA device: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}")
        elif device == "torch":
            torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            X_train = torch.from_numpy(X_train).to(device=torch_device)
            X_test = torch.from_numpy(X_test).to(device=torch_device)
            y_train = torch.from_numpy(y_train).to(device=torch_device)
            y_test = torch.from_numpy(y_test).to(device=torch_device)
            print(f"Using torch device: {torch.cuda.get_device_name(X_train.device) if X_train.is_cuda else 'cpu'}")
        else:
            assert device == "cpu", "Invalid device specified."

        return CategoricalTrainingDataset(
            dataset=dataset.to_crs("EPSG:4326"),
            X=DatasetInputs(data=model_inputs, train=X_train, test=X_test),
            y=DatasetLabels(binned=binned, train=y_train, test=y_test, raw_values=model_labels),
            z=model_labels,
            split=split,
        )

    def create_cat_training_dataset(
        self, task: Task, device: Literal["cpu", "cuda", "torch"]
    ) -> CategoricalTrainingDataset:
        """Create a categorical dataset for training.

        Args:
            task (Task): Task type.
            device (Literal["cpu", "cuda", "torch"]): Device to load tensors onto.

        Returns:
            CategoricalTrainingDataset: The prepared categorical training dataset.

        """
        dataset = self.create(filter_target_col=self.covcol)
        return self._cat_and_split(dataset, task, device)
