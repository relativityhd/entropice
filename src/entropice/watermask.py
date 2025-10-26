"""Helpers for the watermask."""

import geopandas as gpd

from entropice.paths import watermask_file


def open():
    """Open the watermask shapefile.

    Returns:
        GeoDataFrame: The watermask polygons.

    """
    watermask = gpd.read_file(watermask_file)
    return watermask


def clip_grid(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Clip the input GeoDataFrame with the watermask.

    Args:
        gdf (gpd.GeoDataFrame): The input GeoDataFrame to clip.

    Returns:
        gpd.GeoDataFrame: The clipped GeoDataFrame.

    """
    watermask = open()
    watermask = watermask.to_crs("EPSG:3413")
    gdf = gdf.overlay(watermask, how="difference")
    return gdf
