from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Literal

import cupy_xarray
import geopandas as gpd
import numpy as np
import odc.geo.geobox
import shapely
import shapely.ops
import xarray as xr
import xdggs
import xvec
from rich.progress import track
from shapely.geometry import LineString, Polygon
from stopuhr import stopwatch
from xdggs.healpix import HealpixInfo

from entropice import grids


@dataclass
class _Aggregations:
    mean: bool = True
    sum: bool = False
    std: bool = False
    min: bool = False
    max: bool = False
    quantiles: list[float] = field(default_factory=lambda: [])

    def varnames(self, vars: list[str] | str) -> list[str]:
        if isinstance(vars, str):
            vars = [vars]
        agg_vars = []
        for var in vars:
            if self.mean:
                agg_vars.append(f"{var}_mean")
            if self.sum:
                agg_vars.append(f"{var}_sum")
            if self.std:
                agg_vars.append(f"{var}_std")
            if self.min:
                agg_vars.append(f"{var}_min")
            if self.max:
                agg_vars.append(f"{var}_max")
            for q in self.quantiles:
                q_int = int(q * 100)
                agg_vars.append(f"{var}_p{q_int}")
        return agg_vars


def _crosses_antimeridian(geom: Polygon) -> bool:
    coords = shapely.get_coordinates(geom)
    crosses_any_meridian = (coords[:, 0] > 0).any() and (coords[:, 0] < 0).any()
    return crosses_any_meridian and abs(coords[:, 0]).max() > 90


def _split_antimeridian_cell(geom: Polygon) -> list[Polygon]:
    # Assumes that it is a antimeridian hex
    coords = shapely.get_coordinates(geom)
    for i in range(coords.shape[0]):
        if coords[i, 0] < 0:
            coords[i, 0] += 360
    geom = Polygon(coords)
    antimeridian = LineString([[180, -90], [180, 90]])
    polys = shapely.ops.split(geom, antimeridian)
    return list(polys.geoms)


def _check_geom(geobox: odc.geo.geobox.GeoBox, geom: odc.geo.Geometry) -> bool:
    enclosing = geobox.enclosing(geom)
    x, y = enclosing.shape
    if x <= 1 or y <= 1:
        return False
    roi: tuple[slice, slice] = geobox.overlap_roi(enclosing)
    roix, roiy = roi
    return (roix.stop - roix.start) > 1 and (roiy.stop - roiy.start) > 1


@stopwatch("Getting corrected geometries", log=False)
def _get_corrected_geoms(inp: tuple[Polygon, odc.geo.geobox.GeoBox, str]) -> list[odc.geo.Geometry]:
    geom, gbox, crs = inp
    # cell.geometry is a shapely Polygon
    if not _crosses_antimeridian(geom):
        geoms = [geom]
    # Split geometry in case it crossed antimeridian
    else:
        geoms = _split_antimeridian_cell(geom)

    geoms = [odc.geo.Geometry(g, crs=crs) for g in geoms]
    geoms = list(filter(lambda g: _check_geom(gbox, g), geoms))
    return geoms


@stopwatch("Correcting geometries")
def get_corrected_geometries(grid_gdf: gpd.GeoDataFrame, gbox: odc.geo.geobox.GeoBox):
    """Get corrected geometries for antimeridian-crossing polygons.

    Args:
        grid_gdf (gpd.GeoDataFrame): Grid GeoDataFrame.
        gbox (odc.geo.geobox.GeoBox): GeoBox for spatial reference.

    Returns:
        list[list[odc.geo.Geometry]]: List of corrected, georeferenced geometries.

    """
    with ProcessPoolExecutor(max_workers=20) as executor:
        cell_geometries = list(
            executor.map(_get_corrected_geoms, [(row.geometry, gbox, grid_gdf.crs) for _, row in grid_gdf.iterrows()])
        )
    return cell_geometries


@stopwatch("Aggregating cell data", log=False)
def _agg_cell_data(flattened: xr.Dataset, aggregations: _Aggregations):
    cell_data = {}
    for var in flattened.data_vars:
        if aggregations.mean:
            cell_data[f"{var}_mean"] = flattened[var].mean(dim="z", skipna=True)
        if aggregations.sum:
            cell_data[f"{var}_sum"] = flattened[var].sum(dim="z", skipna=True)
        if aggregations.std:
            cell_data[f"{var}_std"] = flattened[var].std(dim="z", skipna=True)
        if aggregations.min:
            cell_data[f"{var}_min"] = flattened[var].min(dim="z", skipna=True)
        if aggregations.max:
            cell_data[f"{var}_max"] = flattened[var].max(dim="z", skipna=True)
        if len(aggregations.quantiles) > 0:
            quantile_values = flattened[var].quantile(
                q=aggregations.quantiles,
                dim="z",
                skipna=True,
            )
            for q, qv in zip(aggregations.quantiles, quantile_values):
                q_int = int(q * 100)
                cell_data[f"{var}_p{q_int}"] = qv
    # Transform to numpy arrays
    for key in cell_data:
        cell_data[key] = cell_data[key].cupy.as_numpy().values
    return cell_data


@stopwatch("Extracting cell data", log=False)
def _extract_cell_data(ds: xr.Dataset, geom: odc.geo.Geometry, aggregations: _Aggregations):
    spatdims = ["latitude", "longitude"] if "latitude" in ds.dims and "longitude" in ds.dims else ["y", "x"]
    cropped: xr.Dataset = ds.odc.crop(geom).drop_vars("spatial_ref")
    flattened = cropped.stack(z=spatdims)
    if flattened.z.size > 3000:
        flattened = flattened.cupy.as_cupy()
    cell_data = _agg_cell_data(flattened, aggregations)
    return cell_data

    # with np.errstate(divide="ignore", invalid="ignore"):
    #     cell_data = cropped.mean(spatdims)
    # return {var: cell_data[var].values for var in cell_data.data_vars}


@stopwatch("Extracting split cell data", log=False)
def _extract_split_cell_data(ds: xr.Dataset, geoms: list[odc.geo.Geometry], aggregations: _Aggregations):
    spatdims = ["latitude", "longitude"] if "latitude" in ds.dims and "longitude" in ds.dims else ["y", "x"]
    cropped: list[xr.Dataset] = [ds.odc.crop(geom).drop_vars("spatial_ref") for ds, geom in zip(ds, geoms)]
    flattened = xr.concat([c.stack(z=spatdims) for c in cropped], dim="z")
    cell_data = _agg_cell_data(flattened, aggregations)
    return cell_data

    # partial_counts = [part.notnull().sum(dim=spatdims) for part in parts]
    # with np.errstate(divide="ignore", invalid="ignore"):
    #    partial_means = [part.sum(dim=spatdims) for part in parts]
    # n = xr.concat(partial_counts, dim="part").sum("part")
    # cell_data = xr.concat(partial_means, dim="part").sum("part") / n
    # return {var: cell_data[var].values for var in cell_data.data_vars}


@stopwatch("Aligning data with grid")
def _align_data(
    grid_gdf: gpd.GeoDataFrame,
    unaligned: xr.Dataset,
    aggregations: _Aggregations,
) -> dict[str, np.ndarray]:
    # Persist the dataset, as all the operations here MUST NOT be lazy
    unaligned = unaligned.load()

    cell_geometries = get_corrected_geometries(grid_gdf, unaligned.odc.geobox)
    other_dims_shape = tuple(
        [unaligned.sizes[dim] for dim in unaligned.dims if dim not in ["y", "x", "latitude", "longitude"]]
    )
    data_shape = (len(cell_geometries), *other_dims_shape)
    data = {var: np.full(data_shape, np.nan, dtype=np.float32) for var in aggregations.varnames(unaligned.data_vars)}
    with ProcessPoolExecutor(max_workers=10) as executor:
        futures = {}
        for i, geoms in track(
            enumerate(cell_geometries), total=len(cell_geometries), description="Submitting cell extraction tasks..."
        ):
            if len(geoms) == 0:
                continue
            elif len(geoms) == 1:
                geom = geoms[0]
                # Reduce the amount of data needed to be sent to the worker
                # Since we dont mask the data, only isel operations are done here
                # Thus, to properly extract the subset, another masked crop needs to be done in the worker
                unaligned_subset = unaligned.odc.crop(geom, apply_mask=False)
                fut = executor.submit(_extract_cell_data, unaligned_subset, geom, aggregations)
            else:
                # Same as above but for multiple parts
                unaligned_subsets = [unaligned.odc.crop(geom, apply_mask=False) for geom in geoms]
                fut = executor.submit(_extract_split_cell_data, unaligned_subsets, geoms, aggregations)
            futures[fut] = i

        for future in track(
            as_completed(futures), total=len(futures), description="Spatially aggregating ERA5 data..."
        ):
            i = futures[future]
            cell_data = future.result()
            for var in unaligned.data_vars:
                data[var][i, :] = cell_data[var]
    return data


def aggregate_raster_into_grid(
    raster: xr.Dataset,
    grid_gdf: gpd.GeoDataFrame,
    aggregations: _Aggregations,
    grid: Literal["hex", "healpix"],
    level: int,
):
    aligned = _align_data(grid_gdf, raster, aggregations)

    cell_ids = grids.get_cell_ids(grid, level)

    dims = ["cell_ids"]
    coords = {"cell_ids": cell_ids}
    for dim in raster.dims:
        if dim not in ["y", "x", "latitude", "longitude"]:
            dims.append(dim)
            coords[dim] = raster.coords[dim]

    data_vars = {var: (dims, values) for var, values in aligned.items()}
    ongrid = xr.Dataset(
        data_vars,
        coords=coords,
    )
    gridinfo = {
        "grid_name": "h3" if grid == "hex" else grid,
        "level": level,
    }
    if grid == "healpix":
        gridinfo["indexing_scheme"] = "nested"
    ongrid.cell_ids.attrs = gridinfo
    for var in raster.data_vars:
        for v in aggregations.varnames(var):
            ongrid[v].attrs = raster[var].attrs

    ongrid = xdggs.decode(ongrid)
    return ongrid
