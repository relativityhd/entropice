"""Data ingestion modules for external data sources.

This package contains modules for processing and ingesting data from various
external sources into the Entropice system:

- darts: Retrogressive Thaw Slump (RTS) labels from DARTS v2 dataset
- era5: Climate data from ERA5 reanalysis
- arcticdem: Terrain data from ArcticDEM
- alphaearth: Satellite image embeddings from AlphaEarth/Google Earth Engine
"""

from . import alphaearth, arcticdem, darts, era5

__all__ = ["alphaearth", "arcticdem", "darts", "era5"]
