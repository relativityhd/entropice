"""Labels of Retrogressive-Thaw-Slumps (RTS).

Assumes that the level 1 and level 2 DARTS features have been downloaded into $DATA_DIR / entropyc-rts / darts: https://arcticdata.io/catalog/view/doi:10.18739/A22B8VD7C

Author: Tobias Hölzer
Date: October 2025
"""

from typing import Literal

import cyclopts
import geopandas as gpd
import pandas as pd
from rich import pretty, print, traceback
from rich.progress import track
from stopuhr import stopwatch

from entropice.spatial import grids
from entropice.utils.paths import darts_ml_training_labels_repo, dartsl2_cov_file, dartsl2_file, get_darts_rts_file

traceback.install()
pretty.install()

cli = cyclopts.App(name="darts-rts")


@cli.command()
def extract_darts_rts(grid: Literal["hex", "healpix"], level: int):
    """Extract RTS labels from DARTS dataset.

    Args:
        grid (Literal["hex", "healpix"]): The grid type to use.
        level (int): The grid level to use.

    """
    with stopwatch("Load data"):
        darts_l2 = gpd.read_parquet(dartsl2_file)
        darts_cov_l2 = gpd.read_parquet(dartsl2_cov_file)
        grid_gdf = grids.open(grid, level)

    with stopwatch("Extract RTS labels"):
        grid_l2 = grid_gdf.overlay(darts_l2.to_crs(grid_gdf.crs), how="intersection")
        grid_cov_l2 = grid_gdf.overlay(darts_cov_l2.to_crs(grid_gdf.crs), how="intersection")

    years = list(grid_cov_l2["year"].unique())
    for year in track(years, total=len(years), description="Processing years..."):
        with stopwatch("Processing RTS", log=False):
            subset = grid_l2[grid_l2["year"] == year]
            subset_cov = grid_cov_l2[grid_cov_l2["year"] == year]

            counts = subset.groupby("cell_id").size()
            grid_gdf[f"darts_{year}_rts_count"] = grid_gdf.cell_id.map(counts)

            areas = subset.groupby("cell_id").apply(lambda x: x.geometry.area.sum(), include_groups=False)
            grid_gdf[f"darts_{year}_rts_area"] = grid_gdf.cell_id.map(areas)

            areas_cov = subset_cov.groupby("cell_id").apply(lambda x: x.geometry.area.sum(), include_groups=False)
            grid_gdf[f"darts_{year}_covered_area"] = grid_gdf.cell_id.map(areas_cov)
            grid_gdf[f"darts_{year}_coverage"] = grid_gdf[f"darts_{year}_covered_area"] / grid_gdf.geometry.area

            grid_gdf[f"darts_{year}_rts_density"] = (
                grid_gdf[f"darts_{year}_rts_area"] / grid_gdf[f"darts_{year}_covered_area"]
            )

            # Apply corrections to NaNs
            covered = ~grid_gdf[f"darts_{year}_coverage"].isna()
            grid_gdf.loc[covered, f"darts_{year}_rts_count"] = grid_gdf.loc[covered, f"darts_{year}_rts_count"].fillna(
                0.0
            )
            grid_gdf.loc[covered, f"darts_{year}_rts_density"] = grid_gdf.loc[
                covered, f"darts_{year}_rts_density"
            ].fillna(0.0)
            grid_gdf[f"darts_{year}_has_coverage"] = covered
            grid_gdf[f"darts_{year}_has_rts"] = grid_gdf[f"darts_{year}_rts_count"] > 0

    grid_gdf["darts_has_coverage"] = grid_gdf[[f"darts_{year}_coverage" for year in years]].any(axis=1)
    grid_gdf["darts_has_rts"] = grid_gdf[[f"darts_{year}_rts_count" for year in years]].any(axis=1)

    darts_counts_columns = [c for c in grid_gdf.columns if c.startswith("darts_") and c.endswith("_rts_count")]
    darts_counts = grid_gdf[darts_counts_columns]
    grid_gdf["darts_rts_count"] = darts_counts.dropna(axis=0, how="all").sum(axis=1)

    darts_density_columns = [c for c in grid_gdf.columns if c.startswith("darts_") and c.endswith("_rts_density")]
    darts_density = grid_gdf[darts_density_columns]
    grid_gdf["darts_rts_density"] = darts_density.dropna(axis=0, how="all").max(axis=1)

    output_path = get_darts_rts_file(grid, level)
    grid_gdf.to_parquet(output_path)
    print(f"Saved RTS labels to {output_path}")
    stopwatch.summary()


@cli.command()
def extract_darts_mllabels(grid: Literal["hex", "healpix"], level: int):
    with stopwatch("Load data"):
        grid_gdf = grids.open(grid, level)
        darts_mllabels = (
            gpd.GeoDataFrame(
                pd.concat([gpd.read_file(f) for f in darts_ml_training_labels_repo.glob("**/TrainingLabel*.gpkg")])
            )
            .reset_index(drop=True)
            .to_crs(grid_gdf.crs)
        )
        # Filter out invalid labels
        darts_mllabels = darts_mllabels[darts_mllabels.geometry.is_valid]
        # Remove overlapping labels by dissolving
        darts_mllabels = darts_mllabels[["geometry"]].dissolve().explode()

        darts_cov_mllabels = (
            gpd.GeoDataFrame(
                pd.concat([gpd.read_file(f) for f in darts_ml_training_labels_repo.glob("**/ImageFootprints*.gpkg")])
            )
            .reset_index(drop=True)
            .to_crs(grid_gdf.crs)
        )
        darts_cov_mllabels = darts_cov_mllabels[["geometry"]].dissolve().explode()
    with stopwatch("Extract RTS labels"):
        grid_mllabels = grid_gdf.overlay(darts_mllabels.to_crs(grid_gdf.crs), how="intersection")
        grid_cov_mllabels = grid_gdf.overlay(darts_cov_mllabels.to_crs(grid_gdf.crs), how="intersection")

    with stopwatch("Processing RTS"):
        counts = grid_mllabels.groupby("cell_id").size()
        grid_gdf["dartsml_rts_count"] = grid_gdf.cell_id.map(counts)

        areas = grid_mllabels.groupby("cell_id").apply(lambda x: x.geometry.area.sum(), include_groups=False)
        grid_gdf["dartsml_rts_area"] = grid_gdf.cell_id.map(areas)

        areas_cov = grid_cov_mllabels.groupby("cell_id").apply(lambda x: x.geometry.area.sum(), include_groups=False)
        grid_gdf["dartsml_covered_area"] = grid_gdf.cell_id.map(areas_cov)
        grid_gdf["dartsml_coverage"] = grid_gdf["dartsml_covered_area"] / grid_gdf.geometry.area
        grid_gdf["dartsml_rts_density"] = grid_gdf["dartsml_rts_area"] / grid_gdf["dartsml_covered_area"]

        # Apply corrections to NaNs
        covered = ~grid_gdf["dartsml_coverage"].isna()
        grid_gdf.loc[covered, "dartsml_rts_count"] = grid_gdf.loc[covered, "dartsml_rts_count"].fillna(0.0)
        grid_gdf.loc[covered, "dartsml_rts_density"] = grid_gdf.loc[covered, "dartsml_rts_density"].fillna(0.0)

        grid_gdf["dartsml_has_coverage"] = covered
        grid_gdf["dartsml_has_rts"] = grid_gdf["dartsml_rts_count"] > 0

    output_path = get_darts_rts_file(grid, level, labels=True)
    grid_gdf.to_parquet(output_path)
    print(f"Saved RTS labels to {output_path}")
    stopwatch.summary()


def main():  # noqa: D103
    cli()


if __name__ == "__main__":
    main()
