#! /bin/bash

pixi run darts extract_darts_mllabels --grid hex --level 3
pixi run darts extract_darts_mllabels --grid hex --level 4
pixi run darts extract_darts_mllabels --grid hex --level 5
pixi run darts extract_darts_mllabels --grid hex --level 6
pixi run darts extract_darts_mllabels --grid healpix --level 6
pixi run darts extract_darts_mllabels --grid healpix --level 7
pixi run darts extract_darts_mllabels --grid healpix --level 8
pixi run darts extract_darts_mllabels --grid healpix --level 9
pixi run darts extract_darts_mllabels --grid healpix --level 10