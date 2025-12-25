#!/bin/bash

pixi run train --grid hex --level 5 --target darts_mllabels --n-iter 1000 --task density --model espa
pixi run train --grid hex --level 5 --target darts_mllabels --n-iter 1000 --task density --model xgboost