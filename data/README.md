# Data

No images or ground-truth files are distributed with this repository. Both datasets are owned
by third parties and should be downloaded from the original sources into the layout below.
By default the scripts read from `<repo>/data`. Another location may be given with
`--data-dir PATH` or with the environment variable `TRIFOCAL_DATA`.

```
data/
├── corridor/                      Oxford corridor sequence (Table 5.10.1)
│   ├── bt.000.pgm ... bt.010.pgm  images; only bt.000, bt.004 and bt.008 are used
│   ├── bt.000.P   ... bt.010.P    3x4 ground-truth camera matrices
│   └── bt.p3d, bt.l3d             3D points and lines (not used by the scripts)
└── kitti/                         KITTI raw drive 2011_09_26_0117 (optional, not in the paper)
    ├── 2011_09_26/calib_*.txt
    └── 2011_09_26_2011_09_26_drive_0117_sync/{image_00,oxts}/data/
```

## Oxford corridor sequence (needed for Table 5.10.1)

The corridor sequence is provided by the Visual Geometry Group, University of Oxford, on its
multi-view data page (<https://www.robots.ox.ac.uk/~vgg/data/mview/>). Download the images and
the camera matrices of the Corridor sequence and unpack them into `data/corridor/`, i.e., the
files `data/corridor/bt.000.pgm` and `data/corridor/bt.000.P` should exist. The page does not
state an open license for the data, so we link to it rather than copy it. Please acknowledge
the Visual Geometry Group when using the sequence.

## KITTI raw data (optional `kitti` mode)

The KITTI raw data (<https://www.cvlibs.net/datasets/kitti/raw_data.php>) are published under
the Creative Commons Attribution-NonCommercial-ShareAlike 3.0 license and are intended for
academic use. If you use them, please cite A. Geiger, P. Lenz, C. Stiller and R. Urtasun,
"Vision meets Robotics: The KITTI Dataset", IJRR, 2013.

The command `python experiments/eval_real_images.py kitti` downloads only what it needs from
the public KITTI archive, namely 21 grayscale frames, their OXTS records and three calibration
files (about 6 MB in total), and stores them under `data/kitti/`. Running it implies that you
accept the KITTI license and terms of use.
