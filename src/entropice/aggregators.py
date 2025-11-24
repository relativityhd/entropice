"""Aggregation helpers."""

import gc
import os
import sys
from collections import defaultdict
from collections.abc import Callable, Generator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import cache
from typing import Literal

import geopandas as gpd
import numpy as np
import odc.geo.geobox
import pandas as pd
import psutil
import shapely
import shapely.ops
import sklearn
import xarray as xr
import xdggs
import xvec
from rich import print
from rich.progress import track
from shapely.geometry import LineString, Polygon
from stopuhr import stopwatch
from xdggs.healpix import HealpixInfo

from entropice import grids


@dataclass(frozen=True)
class _Aggregations:
    # ! The ordering is super important for this class!
    mean: bool = True
    sum: bool = False
    std: bool = False
    min: bool = False
    max: bool = False
    median: bool = False  # Will be mapped as quantile 0.5
    quantiles: tuple[float] = field(default_factory=tuple)

    def __post_init__(self):
        assert isinstance(self.quantiles, tuple), "Quantiles must be a tuple, ortherwise the class is not hashable"
        if self.median and 0.5 in self.quantiles:
            raise ValueError("Median aggregation cannot be used together with quantile 0.5")

    @cache
    def __len__(self) -> int:
        length = 0
        if self.mean:
            length += 1
        if self.sum:
            length += 1
        if self.std:
            length += 1
        if self.min:
            length += 1
        if self.max:
            length += 1
        if self.median and 0.5 not in self.quantiles:
            length += 1
        length += len(self.quantiles)
        return length

    def aggnames(self) -> list[str]:
        names = []
        if self.mean:
            names.append("mean")
        if self.sum:
            names.append("sum")
        if self.std:
            names.append("std")
        if self.min:
            names.append("min")
        if self.max:
            names.append("max")
        if self.median:
            names.append("median")
        for q in sorted(self.quantiles):  # ? Ordering is important here!
            q_int = int(q * 100)
            names.append(f"p{q_int}")
        return names

    def _agg_cell_data_single(self, flattened_var: xr.DataArray) -> np.ndarray:
        others_shape = tuple([flattened_var.sizes[dim] for dim in flattened_var.dims if dim != "z"])
        cell_data = np.full((len(self), *others_shape), np.nan, dtype=np.float32)
        j = 0
        if self.mean:
            cell_data[j, ...] = flattened_var.mean(dim="z", skipna=True).to_numpy()
            j += 1
        if self.sum:
            cell_data[j, ...] = flattened_var.sum(dim="z", skipna=True).to_numpy()
            j += 1
        if self.std:
            cell_data[j, ...] = flattened_var.std(dim="z", skipna=True).to_numpy()
            j += 1
        if self.min:
            cell_data[j, ...] = flattened_var.min(dim="z", skipna=True).to_numpy()
            j += 1
        if self.max:
            cell_data[j, ...] = flattened_var.max(dim="z", skipna=True).to_numpy()
            j += 1
        if len(self.quantiles) > 0 or self.median:
            quantiles_to_compute = sorted(self.quantiles)  # ? Ordering is important here!
            if self.median:
                quantiles_to_compute.insert(0, 0.5)
            cell_data[j:, ...] = flattened_var.quantile(
                q=quantiles_to_compute,
                dim="z",
                skipna=True,
            ).to_numpy()

    def agg_cell_data(self, flattened: xr.Dataset | xr.DataArray) -> np.ndarray:
        if isinstance(flattened, xr.DataArray):
            return self._agg_cell_data_single(flattened)

        others_shape = tuple([flattened.sizes[dim] for dim in flattened.dims if dim != "z"])
        cell_data = np.full((len(flattened.data_vars), len(self), *others_shape), np.nan, dtype=np.float32)
        for i, var in enumerate(flattened.data_vars):
            cell_data[i, ...] = self._agg_cell_data_single(flattened[var])
        # Transform to numpy arrays
        # if flattened.cupy.is_cupy:
        #     cell_data = cell_data.get()
        return cell_data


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


@stopwatch("Correcting geometries", log=False)
def _get_corrected_geoms(inp: tuple[Polygon, odc.geo.geobox.GeoBox, str]) -> list[odc.geo.Geometry]:
    geom, gbox, crs = inp
    # cell.geometry is a shapely Polygon
    if crs != "EPSG:4326" or not _crosses_antimeridian(geom):
        geoms = [geom]
    # Split geometry in case it crossed antimeridian
    else:
        geoms = _split_antimeridian_cell(geom)

    geoms = [odc.geo.Geometry(g, crs=crs) for g in geoms]
    geoms = list(filter(lambda g: _check_geom(gbox, g), geoms))
    return geoms


@stopwatch("Extracting cell data", log=False)
def _extract_cell_data(cropped: xr.Dataset | xr.DataArray, aggregations: _Aggregations):
    spatdims = ["latitude", "longitude"] if "latitude" in cropped.dims and "longitude" in cropped.dims else ["y", "x"]
    flattened = cropped.stack(z=spatdims)  # noqa: PD013
    # if flattened.z.size > 3000:
    #     flattened = flattened.cupy.as_cupy()
    cell_data = aggregations.agg_cell_data(flattened)
    return cell_data


@stopwatch("Extracting split cell data", log=False)
def _extract_split_cell_data(cropped_list: list[xr.Dataset | xr.DataArray], aggregations: _Aggregations):
    spatdims = (
        ["latitude", "longitude"]
        if "latitude" in cropped_list[0].dims and "longitude" in cropped_list[0].dims
        else ["y", "x"]
    )
    flattened = xr.concat([c.stack(z=spatdims) for c in cropped_list], dim="z")  # noqa: PD013
    cell_data = aggregations.agg_cell_data(flattened)
    return cell_data


@stopwatch("Cropping (and reading?) cell data", log=False)
def _read_cell_data(unaligned: xr.Dataset | xr.DataArray, geom: odc.geo.Geometry) -> xr.Dataset:
    cropped: xr.Dataset = unaligned.odc.crop(geom, apply_mask=True).drop_vars("spatial_ref")
    return cropped.compute()


@stopwatch("Cropping (and reading?) split cell data", log=False)
def _read_split_cell_data(unaligned: xr.Dataset | xr.DataArray, geoms: list[odc.geo.Geometry]) -> list[xr.Dataset]:
    cropped: list[xr.Dataset] = [unaligned.odc.crop(geom, apply_mask=True).drop_vars("spatial_ref") for geom in geoms]
    return [c.compute() for c in cropped]


@stopwatch("Processing cell", log=False)
def _process_geom(poly: Polygon, unaligned: xr.Dataset | xr.DataArray, aggregations: _Aggregations):
    geoms = _get_corrected_geoms((poly, unaligned.odc.geobox, unaligned.odc.crs))
    if len(geoms) == 0:
        raise ValueError("No geometries to process")
    elif len(geoms) == 1:
        cropped = _read_cell_data(unaligned, geoms[0])
        cell_data = _extract_cell_data(cropped, aggregations)
    else:
        cropped = _read_split_cell_data(unaligned, geoms)
        cell_data = _extract_split_cell_data(cropped, aggregations)
    return cell_data


def _partition_grid(grid_gdf: gpd.GeoDataFrame, n_partitions: int) -> Generator[gpd.GeoDataFrame]:
    # ! TODO: Adjust for antimeridian crossing, this is only needed if CRS is not 3413
    # Simple partitioning by splitting the GeoDataFrame into n_partitions parts
    centroids = pd.DataFrame({"x": grid_gdf.geometry.centroid.x, "y": grid_gdf.geometry.centroid.y})
    labels = sklearn.cluster.KMeans(n_clusters=n_partitions, random_state=42).fit_predict(centroids)
    for i in range(n_partitions):
        partition = grid_gdf[labels == i]
        yield partition


class _MemoryProfiler:
    def __init__(self):
        self.process = psutil.Process()
        self._logs = defaultdict(list)

    def log_memory(self, message: str, log: bool = True):
        mem = self.process.memory_info().rss / 1024**3
        self._logs[message].append(mem)
        if log:
            print(f"[MemoryProfiler] {message}: {mem:.2f} GB")

    def summary(self):
        summary_lines = ["[MemoryProfiler] Memory usage summary:"]
        for message, mems in self._logs.items():
            mems_str = [f"{m:.2f}" for m in mems]
            summary_lines.append(f"  {message}: min={min(mems):.2f} GB, max={max(mems):.2f} GB")
            summary_lines.append(f"    Measurements: {', '.join(mems_str)}")
        return "\n".join(summary_lines)


memprof = None


def _init_worker():
    global memprof
    memprof = _MemoryProfiler()


def _align_partition(
    grid_partition_gdf: gpd.GeoDataFrame,
    raster: xr.Dataset | Callable[[], xr.Dataset],
    aggregations: _Aggregations,
    pxbuffer: int,
):
    # Strategy for each cell:
    # 1. Correct the geometry to account for the antimeridian
    # 2. Cop the dataset and load the data into memory
    # 3. Aggregate the data
    # 4. Store the aggregated data in the correct location in the output arrays

    # Steps 1-3 are done in different Processes, since all of these steps are CPU bound
    # Even the reading part is CPU bound, since it involves applying masks and cropping the data
    # Also, the backend (icechunk or zarr) can do some computations, like combining chunks together

    # For the Arcticdem on Hex3 grid the avg. time per task is:
    # 1. ~0.01s
    # 2. ~1-3s
    # 3. ~10-20s
    # And for Hex6:
    # 1. unmeasurable
    # 2. ~0.1-0.3s
    # 3. ~0.05s

    memprof.log_memory("Before reading partial raster", log=False)

    if callable(raster) and not isinstance(raster, xr.Dataset):
        raster = raster()

    if hasattr(raster, "__dask_graph__"):
        graph_size = len(raster.__dask_graph__())
        graph_memory = sys.getsizeof(raster.__dask_graph__()) / 1024**2
        print(f"Raster graph size: {graph_size} tasks, {graph_memory:.2f} MB")

    others_shape = tuple([raster.sizes[dim] for dim in raster.dims if dim not in ["y", "x", "latitude", "longitude"]])
    data_shape = (len(grid_partition_gdf), len(raster.data_vars), len(aggregations), *others_shape)
    data = np.full(data_shape, np.nan, dtype=np.float32)

    partial_extent = odc.geo.BoundingBox(*grid_partition_gdf.total_bounds, crs=grid_partition_gdf.crs)
    partial_extent = partial_extent.buffered(
        raster.odc.geobox.resolution.x * pxbuffer,
        raster.odc.geobox.resolution.y * pxbuffer,
    )  # buffer by pxbuffer pixels
    with stopwatch("Cropping raster to partition extent", log=False):
        try:
            partial_raster = raster.odc.crop(partial_extent, apply_mask=False).compute()
        except Exception as e:
            print(f"Error cropping raster to partition extent: {e}")
            return data

    print(f"{os.getpid()}: Partial raster size: {partial_raster.nbytes / 1e9:.2f} GB ({len(grid_partition_gdf)} cells)")
    memprof.log_memory("After reading partial raster", log=True)

    with ProcessPoolExecutor(
        max_workers=60,
    ) as executor:
        futures = {}
        for i, (idx, row) in enumerate(grid_partition_gdf.iterrows()):
            # ? Splitting the geometries already here and passing only the cropped data to the worker to
            # reduce pickling overhead
            geoms = _get_corrected_geoms((row.geometry, partial_raster.odc.geobox, partial_raster.odc.crs))
            if len(geoms) == 0:
                continue
            elif len(geoms) == 1:
                cropped = [_read_cell_data(partial_raster, geoms[0])]
            else:
                cropped = _read_split_cell_data(partial_raster, geoms)
            futures[executor.submit(_extract_split_cell_data, cropped, aggregations)] = i

            # Clean up immediately after submitting
            del geoms, cropped  # Added this line

        for future in as_completed(futures):
            i = futures[future]
            try:
                cell_data = future.result()
            except (SystemError, SystemExit, KeyboardInterrupt) as e:
                raise e
            except Exception as e:
                print(f"Error processing cell {i}: {e}")
                continue
            data[i, ...] = cell_data
            del cell_data, futures[future]

    # for i, (idx, row) in enumerate(grid_partition_gdf.iterrows()):
    #     try:
    #         cell_data = _process_geom(row.geometry, partial_raster, aggregations)
    #     except (SystemError, SystemExit, KeyboardInterrupt) as e:
    #         raise e
    #     except Exception as e:
    #         print(f"Error processing cell {row['cell_id']}: {e}")
    #         continue
    #     data[i, ...] = cell_data

    partial_raster.close()
    raster.close()
    del partial_raster, raster, future, futures
    gc.collect()
    memprof.log_memory("After cleaning", log=True)

    print("Finished processing partition")
    print("### Stopwatch summary ###\n")
    print(stopwatch.summary())
    print("### Memory summary ###\n")
    print(memprof.summary())
    print("#########################")
    # with ProcessPoolExecutor(
    #     max_workers=max_workers,
    #     initializer=_init_partial_raster_global,
    #     initargs=(raster, grid_partition_gdf, pxbuffer),
    # ) as executor:
    #     futures = {
    #         executor.submit(_process_geom_global, row.geometry, aggregations): i
    #         for i, (idx, row) in enumerate(grid_partition_gdf.iterrows())
    #     }

    #     others_shape = tuple(
    #         [raster.sizes[dim] for dim in raster.dims if dim not in ["y", "x", "latitude", "longitude"]]
    #     )
    #     data_shape = (len(futures), len(raster.data_vars), len(aggregations), *others_shape)
    #     print(f"Allocating partial data array of shape {data_shape}")
    #     data = np.full(data_shape, np.nan, dtype=np.float32)

    #     lap = time.time()
    #     for future in track(
    #         as_completed(futures),
    #         total=len(futures),
    #         description="Spatially aggregating ERA5 data...",
    #     ):
    #         print(f"time since last cell: {time.time() - lap:.2f}s")
    #         i = futures[future]
    #         try:
    #             cell_data = future.result()
    #             data[i, ...] = cell_data
    #         except Exception as e:
    #             print(f"Error processing cell {i}: {e}")
    #             continue
    #         finally:
    #             # Try to free memory
    #             del futures[future], future
    #             if "cell_data" in locals():
    #                 del cell_data
    #             gc.collect()
    #             lap = time.time()
    return data


@stopwatch("Aligning data with grid")
def _align_data(
    grid_gdf: gpd.GeoDataFrame,
    raster: xr.Dataset | Callable[[], xr.Dataset],
    aggregations: _Aggregations,
    n_partitions: int,
    max_workers: int,
    pxbuffer: int,
):
    partial_data = {}

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        # initializer=_init_raster_global,
        # initargs=(raster,),
    ) as executor:
        futures = {}
        for i, grid_partition in enumerate(_partition_grid(grid_gdf, n_partitions)):
            futures[
                executor.submit(
                    _align_partition,
                    grid_partition,
                    raster.copy() if isinstance(raster, xr.Dataset) else raster,
                    aggregations,
                    pxbuffer,
                )
            ] = i

        print("Submitted all partitions, waiting for results...")

        for future in track(
            as_completed(futures),
            total=len(futures),
            description="Processing grid partitions...",
        ):
            try:
                i = futures[future]
                print(f"Processed partition {i + 1}/{len(futures)}")
                part_data = future.result()
                partial_data[i] = part_data
            except Exception as e:
                print(f"Error processing partition {i}: {e}")
                raise e

    data = np.concatenate([partial_data[i] for i in range(len(partial_data))], axis=0)
    return data


def aggregate_raster_into_grid(
    raster: xr.Dataset | Callable[[], xr.Dataset],
    grid_gdf: gpd.GeoDataFrame,
    aggregations: _Aggregations,
    grid: Literal["hex", "healpix"],
    level: int,
    n_partitions: int = 20,
    max_workers: int = 5,
    pxbuffer: int = 15,
):
    """Aggregate raster data into grid cells.

    Args:
        raster (xr.Dataset | Callable[[], xr.Dataset]): Raster data or a function that returns it.
        grid_gdf (gpd.GeoDataFrame): The grid to aggregate into.
        aggregations (_Aggregations): The aggregations to perform.
        grid (Literal["hex", "healpix"]): The type of grid to use.
        level (int): The level of the grid.
        n_partitions (int, optional): Number of partitions to divide the grid into. Defaults to 20.
        max_workers (int, optional): Maximum number of worker processes. Defaults to 5.
        pxbuffer (int, optional): Pixel buffer around each grid cell. Defaults to 15.

    Returns:
        xr.Dataset: Aggregated data aligned with the grid.

    """
    aligned = _align_data(
        grid_gdf,
        raster,
        aggregations,
        n_partitions=n_partitions,
        max_workers=max_workers,
        pxbuffer=pxbuffer,
    )
    # Dims of aligned: (cell_ids, variables, aggregations, other dims...)

    if callable(raster) and not isinstance(raster, xr.Dataset):
        raster = raster()

    cell_ids = grids.get_cell_ids(grid, level)

    dims = ["cell_ids", "variables", "aggregations"]
    coords = {"cell_ids": cell_ids, "variables": list(raster.data_vars), "aggregations": aggregations.aggnames()}
    for dim in set(raster.dims) - {"y", "x", "latitude", "longitude"}:
        dims.append(dim)
        coords[dim] = raster.coords[dim]

    ongrid = xr.DataArray(aligned, dims=dims, coords=coords).to_dataset("variables")

    gridinfo = {
        "grid_name": "h3" if grid == "hex" else grid,
        "level": level,
    }
    if grid == "healpix":
        gridinfo["indexing_scheme"] = "nested"
    ongrid.cell_ids.attrs = gridinfo
    for var in raster.data_vars:
        ongrid[var].attrs = raster[var].attrs

    ongrid = xdggs.decode(ongrid)
    return ongrid
