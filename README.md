# libstereosgbm
test implementation for SGBM 

## checked environment
- x86_64 PC, Ubuntu 24.04, python3.12, [uv](https://docs.astral.sh/uv/)
- NVIDIA Jetson AGX orin, Ubuntu 20, python3.8, docker

No GPU is needed for StereoSGBM.

## install with uv
Install uv (see https://docs.astral.sh/uv/getting-started/installation/):
```commandline
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create a virtual environment `.venv` with this package and the dev dependencies:
```commandline
git clone https://github.com/katsunori-waragai/libstereosgbm.git
cd libstereosgbm
uv sync --extra dev
```

Run scripts and tests with `uv run` (or activate the environment with `source .venv/bin/activate`):
```commandline
uv run python sgbm_class.py
uv run python sgbm_class_edge.py
uv run pytest test
```

## install with Docker (NVIDIA Jetson)
The Dockerfile is based on an NVIDIA L4T image, and works only on Jetson.
```commandline
sh docker_build.sh
sh docker_run.sh
```

## sample execution
Disparity files (npy) are saved in `./demo-output/` by default.
```commandline
$ uv run python sgbm_class.py -h
usage: sgbm_class.py [-h] [--save_numpy SAVE_NUMPY] [-l LEFT_IMGS] [-r RIGHT_IMGS] [--output_directory OUTPUT_DIRECTORY] [--max_disp MAX_DISP]

optional arguments:
  -h, --help            show this help message and exit
  --save_numpy SAVE_NUMPY
                        save output as numpy arrays
  -l LEFT_IMGS, --left_imgs LEFT_IMGS
                        path to all first (left) frames
  -r RIGHT_IMGS, --right_imgs RIGHT_IMGS
                        path to all second (right) frames
  --output_directory OUTPUT_DIRECTORY
                        directory to save output
  --max_disp MAX_DISP   max disp of geometry encoding volume
```

`usb_cam.py` needs a ZED2i camera connected as a USB camera.
```commandline
$ uv run python usb_cam.py -h
usage: usb_cam.py [-h] [--calc_disparity] [--max_disp MAX_DISP] [--normal] [--reproject] [--axis AXIS] json video_num

disparity tool for ZED2i camera as usb camera

positional arguments:
  json                 json file for camera parameter
  video_num            number in /dev/video

optional arguments:
  -h, --help           show this help message and exit
  --calc_disparity     calc disparity
  --max_disp MAX_DISP  max disp of geometry encoding volume
  --normal             normal map
  --reproject          reproject to 2D
  --axis AXIS          axis to shift(0; to right, 1: to upper, 2: to far)

```

## StereoSGBM

<img src="test/test-imgs/disparity/disparity_motorcycle.png" width="640">
<img src="test/test-imgs/disparity/disparity_playtablep.png" width="640">

<img src="test/test-imgs/edge_disparity/colormap_edge_disparity_motorcycle.png" width="640">
<img src="test/test-imgs/edge_disparity/colormap_edge_disparity_playtablep.png" width="640">

## reference
Original sample code for SGBM:
https://github.com/grzlr/bm_sgbm/blob/master/src/sgbm.py

## npy file viewer and helper script for zed camera(StereoLabs)

    https://github.com/katsunori-waragai/disparity-view

`disparity-view` is a dependency of this package, so it is installed by `uv sync`.
- `view_npy` shows npy files as pseudo-colored images.
- `zed_capture` makes it easy to access a zed camera (needs the ZED SDK).

```commandline
uv run view_npy -h
```

## comparison with ZED SDK based calculation
`zed_sgbm.py` needs a ZED camera and the ZED SDK (python API `pyzed`).
```commandline
python3 zed_sgbm.py
```

`init_params.depth_mode = sl.DEPTH_MODE.ULTRA` is better than this SGBM based calculation.

Note: Absolute values are not checked enough.

