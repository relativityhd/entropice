"""Spatial operations and grid management modules.

This package contains modules for spatial data processing and grid-based operations:

- grids: Discrete global grid system (H3/HEALPix) generation and management
- aggregators: Raster-to-vector spatial aggregation framework
- watermask: Ocean masking utilities
- xvec: Extended vector operations for xarray
"""

from . import aggregators, grids, watermask, xvec

__all__ = ["aggregators", "grids", "watermask", "xvec"]
