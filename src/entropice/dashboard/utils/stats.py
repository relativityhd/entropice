"""General Statistics shared across multiple dashboard pages.

- Dataset statistics: Feature Counts, Class Distributions, Temporal Coverage, all per grid-level-combination
"""

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Literal

import geopandas as gpd
import pandas as pd
import streamlit as st
import xarray as xr
from stopuhr import stopwatch

import entropice.spatial.grids
import entropice.utils.paths
from entropice.dashboard.utils.loaders import TrainingResult
from entropice.ml.dataset import DatasetEnsemble, bin_values, covcol, taskcol
from entropice.utils.types import (
    Grid,
    GridLevel,
    L2SourceDataset,
    TargetDataset,
    Task,
    all_l2_source_datasets,
    all_target_datasets,
    all_tasks,
    grid_configs,
)


@dataclass(frozen=True)
class MemberStatistics:
    """Statistics for a specific dataset member."""

    feature_count: int  # Number of features from this member
    variable_names: list[str]  # Names of variables from this member
    dimensions: dict[str, int]  # Dimension name to size mapping
    coordinates: list[str]  # Names of coordinates from this member
    size_bytes: int  # Size of this member's data on disk in bytes

    @classmethod
    def compute(cls, grid: Grid, level: int, member: L2SourceDataset) -> "MemberStatistics":
        if member == "AlphaEarth":
            store = entropice.utils.paths.get_embeddings_store(grid=grid, level=level)
        elif member in ["ERA5-yearly", "ERA5-seasonal", "ERA5-shoulder"]:
            era5_agg = member.split("-")[1]
            store = entropice.utils.paths.get_era5_stores(era5_agg, grid=grid, level=level)  # ty:ignore[invalid-argument-type]
        elif member == "ArcticDEM":
            store = entropice.utils.paths.get_arcticdem_stores(grid=grid, level=level)
        else:
            raise NotImplementedError(f"Member {member} not implemented.")

        size_bytes = store.stat().st_size
        ds = xr.open_zarr(store, consolidated=False)

        # Delete all coordinates which are not in the dimension
        for coord in ds.coords:
            if coord not in ds.dims:
                ds = ds.drop_vars(coord)
        n_cols_member = len(ds.data_vars)
        for dim in ds.sizes:
            if dim != "cell_ids":
                n_cols_member *= ds.sizes[dim]

        return cls(
            feature_count=n_cols_member,
            variable_names=list(ds.data_vars),
            dimensions=dict(ds.sizes),
            coordinates=list(ds.coords),
            size_bytes=size_bytes,
        )


@dataclass(frozen=True)
class TargetStatistics:
    """Statistics for a specific target dataset."""

    training_cells: dict[Task, int]  # Number of cells used for training
    coverage: dict[Task, float]  # Percentage of total cells covered by training data
    class_counts: dict[Task, dict[str, int]]  # Class name to count mapping per task
    class_distribution: dict[Task, dict[str, float]]  # Class name to percentage mapping per task
    size_bytes: int  # Size of the target dataset on disk in bytes

    @classmethod
    def compute(cls, grid: Grid, level: int, target: TargetDataset, total_cells: int) -> "TargetStatistics":
        if target == "darts_rts":
            target_store = entropice.utils.paths.get_darts_rts_file(grid=grid, level=level)
        elif target == "darts_mllabels":
            target_store = entropice.utils.paths.get_darts_rts_file(grid=grid, level=level, labels=True)
        else:
            raise NotImplementedError(f"Target {target} not implemented.")
        target_gdf = gpd.read_parquet(target_store)
        size_bytes = target_store.stat().st_size
        training_cells: dict[Task, int] = {}
        training_coverage: dict[Task, float] = {}
        class_counts: dict[Task, dict[str, int]] = {}
        class_distribution: dict[Task, dict[str, float]] = {}
        for task in all_tasks:
            task_col = taskcol[task][target]
            cov_col = covcol[target]

            task_gdf = target_gdf[target_gdf[cov_col]]
            training_cells[task] = len(task_gdf)
            training_coverage[task] = len(task_gdf) / total_cells * 100

            model_labels = task_gdf[task_col].dropna()
            if task == "binary":
                binned = model_labels.map({False: "No RTS", True: "RTS"}).astype("category")
            elif task == "count":
                binned = bin_values(model_labels.astype(int), task=task)
            elif task == "density":
                binned = bin_values(model_labels, task=task)
            else:
                raise ValueError("Invalid task.")
            counts = binned.value_counts()
            distribution = counts / counts.sum() * 100
            class_counts[task] = counts.to_dict()  # ty:ignore[invalid-assignment]
            class_distribution[task] = distribution.to_dict()
        return TargetStatistics(
            training_cells=training_cells,
            coverage=training_coverage,
            class_counts=class_counts,
            class_distribution=class_distribution,
            size_bytes=size_bytes,
        )


@dataclass(frozen=True)
class DatasetStatistics:
    """Statistics for a potential dataset at a specific grid and level.

    These statistics are meant to be easily compute without loading a full dataset into memory.
    Further, it is meant to give an overview of all potential potential dataset compositions for a given grid and level.
    """

    total_features: int  # Total number of features available in the dataset
    total_cells: int  # Total number of grid cells potentially covered
    size_bytes: int  # Size of the dataset on disk in bytes
    members: dict[L2SourceDataset, MemberStatistics]  # Statistics per source dataset member
    target: dict[TargetDataset, TargetStatistics]  # Statistics per target dataset

    @staticmethod
    def get_sample_count_df(
        all_stats: dict[GridLevel, "DatasetStatistics"],
    ) -> pd.DataFrame:
        """Convert sample count data to DataFrame."""
        rows = []
        for grid_config in grid_configs:
            stats = all_stats[grid_config.id]
            for target_name, target_stats in stats.target.items():
                for task in all_tasks:
                    training_cells = target_stats.training_cells[task]
                    coverage = target_stats.coverage[task]
                    rows.append(
                        {
                            "Grid": grid_config.display_name,
                            "Target": target_name.replace("darts_", ""),
                            "Task": task.capitalize(),
                            "Samples (Coverage)": training_cells,
                            "Coverage %": coverage,
                            "Grid_Level_Sort": grid_config.sort_key,
                        }
                    )
        return pd.DataFrame(rows)

    @staticmethod
    def get_feature_count_df(
        all_stats: dict[GridLevel, "DatasetStatistics"],
    ) -> pd.DataFrame:
        """Convert feature count data to DataFrame."""
        rows = []
        for grid_config in grid_configs:
            stats = all_stats[grid_config.id]
            data_sources = list(stats.members.keys())

            # Determine minimum cells across all data sources
            min_cells = min(member_stats.dimensions["cell_ids"] for member_stats in stats.members.values())

            # Get sample count from first target dataset (darts_rts)
            first_target = stats.target["darts_rts"]
            total_samples = first_target.training_cells["binary"]

            rows.append(
                {
                    "Grid": grid_config.display_name,
                    "Total Features": stats.total_features,
                    "Data Sources": len(data_sources),
                    "Inference Cells": min_cells,
                    "Total Samples": total_samples,
                    "Grid_Level_Sort": grid_config.sort_key,
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def get_feature_breakdown_df(
        all_stats: dict[GridLevel, "DatasetStatistics"],
    ) -> pd.DataFrame:
        """Convert feature breakdown data to DataFrame for stacked/donut charts."""
        rows = []
        for grid_config in grid_configs:
            stats = all_stats[grid_config.id]
            for member_name, member_stats in stats.members.items():
                rows.append(
                    {
                        "Grid": grid_config.display_name,
                        "Data Source": member_name,
                        "Number of Features": member_stats.feature_count,
                        "Grid_Level_Sort": grid_config.sort_key,
                    }
                )
        return pd.DataFrame(rows)


@st.cache_data
def load_all_default_dataset_statistics() -> dict[GridLevel, DatasetStatistics]:
    dataset_stats: dict[GridLevel, DatasetStatistics] = {}
    for grid_config in grid_configs:
        with stopwatch(f"Loading statistics for grid={grid_config.grid}, level={grid_config.level}"):
            grid_gdf = entropice.spatial.grids.open(grid_config.grid, grid_config.level)  # Ensure grid is registered
            total_cells = len(grid_gdf)
            assert total_cells > 0, "Grid must contain at least one cell."
            target_statistics: dict[TargetDataset, TargetStatistics] = {}
            for target in all_target_datasets:
                target_statistics[target] = TargetStatistics.compute(
                    grid=grid_config.grid,
                    level=grid_config.level,
                    target=target,
                    total_cells=total_cells,
                )
            member_statistics: dict[L2SourceDataset, MemberStatistics] = {}
            for member in all_l2_source_datasets:
                member_statistics[member] = MemberStatistics.compute(
                    grid=grid_config.grid, level=grid_config.level, member=member
                )

            total_features = sum(ms.feature_count for ms in member_statistics.values())
            total_size_bytes = sum(ms.size_bytes for ms in member_statistics.values()) + sum(
                ts.size_bytes for ts in target_statistics.values()
            )
            dataset_stats[grid_config.id] = DatasetStatistics(
                total_features=total_features,
                total_cells=total_cells,
                size_bytes=total_size_bytes,
                members=member_statistics,
                target=target_statistics,
            )

    return dataset_stats


@dataclass(frozen=True)
class EnsembleMemberStatistics:
    n_features: int  # Number of features from this member in the ensemble
    p_features: float  # Percentage of features from this member in the ensemble
    n_nanrows: int  # Number of rows which contain any NaN
    size_bytes: int  # Size of this member's data in the ensemble in bytes

    @classmethod
    def compute(
        cls,
        dataset: gpd.GeoDataFrame,
        member: L2SourceDataset,
        n_features: int,
    ) -> "EnsembleMemberStatistics":
        if member == "AlphaEarth":
            member_dataset = dataset[dataset.columns.str.startswith("embeddings_")]
        elif member == "ArcticDEM":
            member_dataset = dataset[dataset.columns.str.startswith("arcticdem_")]
        elif member in ["ERA5-yearly", "ERA5-seasonal", "ERA5-shoulder"]:
            era5_cols = dataset.columns.str.startswith("era5_")
            cols_with_three_splits = era5_cols & (dataset.columns.str.count("_") == 2)
            cols_with_four_splits = era5_cols & (dataset.columns.str.count("_") == 3)
            cols_with_summer_winter = era5_cols & (dataset.columns.str.contains("_summer|_winter"))
            if member == "ERA5-yearly":
                member_dataset = dataset[cols_with_three_splits]
            elif member == "ERA5-seasonal":
                member_dataset = dataset[cols_with_summer_winter & cols_with_four_splits]
            elif member == "ERA5-shoulder":
                member_dataset = dataset[~cols_with_summer_winter & cols_with_four_splits]
        else:
            raise NotImplementedError(f"Member {member} not implemented.")
        size_bytes_member = member_dataset.memory_usage(deep=True).sum()
        n_features_member = len(member_dataset.columns)
        p_features_member = n_features_member / n_features
        n_rows_with_nan_member = member_dataset.isna().any(axis=1).sum()
        return EnsembleMemberStatistics(
            n_features=n_features_member,
            p_features=p_features_member,
            n_nanrows=n_rows_with_nan_member,
            size_bytes=size_bytes_member,
        )


@dataclass(frozen=True)
class EnsembleDatasetStatistics:
    """Statistics for a specified composition / ensemble at a specific grid and level.

    These statistics are meant to be only computed on user demand, thus by loading a dataset into memory.
    That way, the real number of features and cells after NaN filtering can be reported.
    """

    n_features: int  # Number of features in the dataset
    n_cells: int  # Number of grid cells covered
    n_nanrows: int  # Number of rows which contain any NaN
    size_bytes: int  # Size of the dataset on disk in bytes
    members: dict[L2SourceDataset, EnsembleMemberStatistics]  # Statistics per source dataset member

    @classmethod
    def compute(cls, ensemble: DatasetEnsemble, dataset: gpd.GeoDataFrame | None = None) -> "EnsembleDatasetStatistics":
        dataset = dataset or ensemble.create(filter_target_col=ensemble.covcol)
        # Assert that no column in all-nan
        assert not dataset.isna().all("index").any(), "Some input columns are all NaN"

        size_bytes = dataset.memory_usage(deep=True).sum()
        n_features = len(dataset.columns)
        n_cells = len(dataset)

        # Number of rows which contain any NaN
        n_rows_with_nan = dataset.isna().any(axis=1).sum()

        member_statistics: dict[L2SourceDataset, EnsembleMemberStatistics] = {}
        for member in ensemble.members:
            member_statistics[member] = EnsembleMemberStatistics.compute(
                dataset=dataset,
                member=member,
                n_features=n_features,
            )
        return cls(
            n_features=n_features,
            n_cells=n_cells,
            n_nanrows=n_rows_with_nan,
            size_bytes=size_bytes,
            members=member_statistics,
        )


@dataclass(frozen=True)
class TrainingDatasetStatistics:
    n_samples: int  # Total number of samples in the dataset
    n_features: int  # Number of features
    feature_names: list[str]  # Names of all features
    n_training_samples: int  # Number of cells used for training
    n_test_samples: int  # Number of cells used for testing
    train_test_ratio: float  # Ratio of training to test samples

    class_labels: list[str]  # Ordered list of class labels
    class_intervals: list[tuple[float, float] | tuple[int, int] | tuple[None, None]]  # Min/max raw values per class
    n_classes: int  # Number of classes

    training_class_counts: dict[str, int]  # Class counts in training set
    training_class_distribution: dict[str, float]  # Class percentages in training set
    test_class_counts: dict[str, int]  # Class counts in test set
    test_class_distribution: dict[str, float]  # Class percentages in test set

    raw_value_min: float  # Minimum raw target value
    raw_value_max: float  # Maximum raw target value
    raw_value_mean: float  # Mean raw target value
    raw_value_median: float  # Median raw target value
    raw_value_std: float  # Standard deviation of raw target values

    imbalance_ratio: float  # Smallest class count / largest class count (overall)
    size_bytes: int  # Total memory usage of features in bytes

    @classmethod
    def compute(
        cls,
        ensemble: DatasetEnsemble,
        task: Task,
        dataset: gpd.GeoDataFrame | None = None,
    ) -> "TrainingDatasetStatistics":
        dataset = dataset or ensemble.create(filter_target_col=ensemble.covcol)
        categorical_dataset = ensemble._cat_and_split(dataset, task=task, device="cpu")

        # Sample counts
        n_samples = len(categorical_dataset)
        n_training_samples = len(categorical_dataset.y.train)
        n_test_samples = len(categorical_dataset.y.test)
        train_test_ratio = n_training_samples / n_test_samples if n_test_samples > 0 else 0.0

        # Feature statistics
        n_features = len(categorical_dataset.X.data.columns)
        feature_names = list(categorical_dataset.X.data.columns)
        size_bytes = categorical_dataset.X.data.memory_usage(deep=True).sum()

        # Class information
        class_labels = categorical_dataset.y.labels
        class_intervals = categorical_dataset.y.intervals
        n_classes = len(class_labels)

        # Training class distribution
        train_y_series = pd.Series(categorical_dataset.y.train)
        train_counts = train_y_series.value_counts().sort_index()
        training_class_counts = {class_labels[i]: int(train_counts.get(i, 0)) for i in range(n_classes)}
        train_total = sum(training_class_counts.values())
        training_class_distribution = {
            k: (v / train_total * 100) if train_total > 0 else 0.0 for k, v in training_class_counts.items()
        }

        # Test class distribution
        test_y_series = pd.Series(categorical_dataset.y.test)
        test_counts = test_y_series.value_counts().sort_index()
        test_class_counts = {class_labels[i]: int(test_counts.get(i, 0)) for i in range(n_classes)}
        test_total = sum(test_class_counts.values())
        test_class_distribution = {
            k: (v / test_total * 100) if test_total > 0 else 0.0 for k, v in test_class_counts.items()
        }

        # Raw value statistics
        raw_values = categorical_dataset.y.raw_values
        raw_value_min = float(raw_values.min())
        raw_value_max = float(raw_values.max())
        raw_value_mean = float(raw_values.mean())
        raw_value_median = float(raw_values.median())
        raw_value_std = float(raw_values.std())

        # Imbalance ratio (smallest class / largest class across both splits)
        all_counts = list(training_class_counts.values()) + list(test_class_counts.values())
        nonzero_counts = [c for c in all_counts if c > 0]
        imbalance_ratio = min(nonzero_counts) / max(nonzero_counts) if nonzero_counts else 0.0

        return cls(
            n_samples=n_samples,
            n_features=n_features,
            feature_names=feature_names,
            n_training_samples=n_training_samples,
            n_test_samples=n_test_samples,
            train_test_ratio=train_test_ratio,
            class_labels=class_labels,
            class_intervals=class_intervals,
            n_classes=n_classes,
            training_class_counts=training_class_counts,
            training_class_distribution=training_class_distribution,
            test_class_counts=test_class_counts,
            test_class_distribution=test_class_distribution,
            raw_value_min=raw_value_min,
            raw_value_max=raw_value_max,
            raw_value_mean=raw_value_mean,
            raw_value_median=raw_value_median,
            raw_value_std=raw_value_std,
            imbalance_ratio=imbalance_ratio,
            size_bytes=size_bytes,
        )


@dataclass(frozen=True)
class CVMetricStatistics:
    best_score: float
    mean_score: float
    std_score: float
    worst_score: float
    median_score: float
    mean_cv_std: float | None

    @classmethod
    def compute(cls, result: TrainingResult, metric: str) -> "CVMetricStatistics":
        """Get cross-validation statistics for a metric."""
        score_col = f"mean_test_{metric}"
        std_col = f"std_test_{metric}"

        if score_col not in result.results.columns:
            raise ValueError(f"Metric {metric} not found in results.")

        best_score = result.results[score_col].max()
        mean_score = result.results[score_col].mean()
        std_score = result.results[score_col].std()
        worst_score = result.results[score_col].min()
        median_score = result.results[score_col].median()

        mean_cv_std = None
        if std_col in result.results.columns:
            mean_cv_std = result.results[std_col].mean()

        return CVMetricStatistics(
            best_score=best_score,
            mean_score=mean_score,
            std_score=std_score,
            worst_score=worst_score,
            median_score=median_score,
            mean_cv_std=mean_cv_std,
        )


@dataclass(frozen=True)
class ParameterSpaceSummary:
    parameter: str
    type: Literal["Numeric", "Categorical"]
    min: float | None
    max: float | None
    mean: float | None
    unique_values: int

    @classmethod
    def compute(cls, result: TrainingResult, param_col: str) -> "ParameterSpaceSummary":
        param_name = param_col.replace("param_", "")
        param_values = result.results[param_col].dropna()

        if pd.api.types.is_numeric_dtype(param_values):
            return ParameterSpaceSummary(
                parameter=param_name,
                type="Numeric",
                min=param_values.min(),
                max=param_values.max(),
                mean=param_values.mean(),
                unique_values=param_values.nunique(),
            )
        else:
            unique_vals = param_values.unique()
            return ParameterSpaceSummary(
                parameter=param_name,
                type="Categorical",
                min=None,
                max=None,
                mean=None,
                unique_values=len(unique_vals),
            )


@dataclass(frozen=True)
class CVResultsStatistics:
    metrics: dict[str, CVMetricStatistics]
    parameter_summary: list[ParameterSpaceSummary]

    @classmethod
    def compute(cls, result: TrainingResult) -> "CVResultsStatistics":
        """Get cross-validation statistics for a metric."""
        metrics = result.available_metrics
        metric_stats: dict[str, CVMetricStatistics] = {}
        for metric in metrics:
            metric_stats[metric] = CVMetricStatistics.compute(result, metric)

        param_cols = [col for col in result.results.columns if col.startswith("param_") and col != "params"]
        summary_data = []
        for param_col in param_cols:
            summary_data.append(ParameterSpaceSummary.compute(result, param_col))

        return CVResultsStatistics(metrics=metric_stats, parameter_summary=summary_data)

    def metrics_to_dataframe(self) -> pd.DataFrame:
        """Convert metric statistics to a DataFrame."""
        data = defaultdict(list)
        for metric, stats in self.metrics.items():
            data["Metric"].append(metric)
            data["Best Score"].append(stats.best_score)
            data["Mean Score"].append(stats.mean_score)
            data["Std Dev"].append(stats.std_score)
            data["Worst Score"].append(stats.worst_score)
            data["Median Score"].append(stats.median_score)
            data["Mean CV Std Dev"].append(stats.mean_cv_std)

        return pd.DataFrame(data)

    def parameters_to_dataframe(self) -> pd.DataFrame:
        """Convert parameter summary to a DataFrame."""
        return pd.DataFrame([asdict(p) for p in self.parameter_summary])
