#!/bin/bash

# pixi run era5 download
# pixi run era5 enrich

pixi run era5 spatial-agg --grid hex --level 3
pixi run era5 spatial-agg --grid hex --level 4
pixi run era5 spatial-agg --grid hex --level 5
pixi run era5 spatial-agg --grid hex --level 6

pixi run era5 spatial-agg --grid healpix --level 6
pixi run era5 spatial-agg --grid healpix --level 7
pixi run era5 spatial-agg --grid healpix --level 8
pixi run era5 spatial-agg --grid healpix --level 9
pixi run era5 spatial-agg --grid healpix --level 10
