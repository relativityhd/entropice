#! /bin/bash

# pixi shell
darts extract-darts-rts --grid hex --level 3
darts extract-darts-rts --grid hex --level 4
darts extract-darts-rts --grid hex --level 5
darts extract-darts-rts --grid hex --level 6
darts extract-darts-rts --grid healpix --level 6
darts extract-darts-rts --grid healpix --level 7
darts extract-darts-rts --grid healpix --level 8
darts extract-darts-rts --grid healpix --level 9
darts extract-darts-rts --grid healpix --level 10

darts extract-darts-mllabels --grid hex --level 3
darts extract-darts-mllabels --grid hex --level 4
darts extract-darts-mllabels --grid hex --level 5
darts extract-darts-mllabels --grid hex --level 6
darts extract-darts-mllabels --grid healpix --level 6
darts extract-darts-mllabels --grid healpix --level 7
darts extract-darts-mllabels --grid healpix --level 8
darts extract-darts-mllabels --grid healpix --level 9
darts extract-darts-mllabels --grid healpix --level 10