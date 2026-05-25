# Data Generation

This project learns from synthetic pairs of:

- a 2D shape image representing an occulting object,
- the transit light curve generated when that object crosses a limb-darkened star.

## Pipeline Overview

1. Create shape images.
2. Convert shape images into NumPy arrays.
3. Simulate transit light curves from those arrays with `EightBitTransit`.
4. Convert raw light-curve CSV files into fixed-length `.npy` tensors for ML.

## Shape Creation

The main arbitrary-shape generator is built around Bezier curves:

- `lightcurve_simulation/data_raw/create_a_shape.py`
  - Defines `ShapeGen`.
  - Uses random control points from `bezier.py`.
  - Produces a closed filled silhouette and saves it as a grayscale PNG.
- `lightcurve_simulation/data_raw/create_shapes.py`
  - Batch runner that sweeps across `rad`, `edgy`, and `noEdges`.
  - Intended for generating many training shapes.

The generated shapes are saved as black filled objects on a white background. Later preprocessing converts those pixel values into an opacity map expected by `EightBitTransit`.

## Raw Shape Conventions

The code assumes:

- background pixels are white,
- object pixels are black,
- shapes are centered and rasterized to a fixed image size,
- later stages normalize arrays to `[0, 1]` and then flip values into opacity space:
  - shape/object becomes `1` opacity,
  - background becomes `0` opacity.

## Light-Curve Simulation

Two main simulation patterns appear in the repo.

### Fixed-parameter simulation

- `lightcurve_simulation/data_raw/pll_create_8bit_lc.py`
- `lightcurve_simulation/data_raw/pll_lc_curve_generator.py`

Use this path when you already have one `.npy` file containing many shapes and want to generate light curves for a chosen limb-darkening coefficient and star-to-megastructure size ratio.

Key implementation details:

- `TransitingImage` from `EightBitTransit` is used to simulate each transit.
- Shapes are padded before simulation so the object crosses a larger stellar disk.
- The simulator uses a quadratic limb-darkening law.
- A typical time grid is `np.linspace(-35, 35, 1000)`.
- Each generated light curve is saved as a CSV file.

### Randomized-parameter simulation for training diversity

- `lightcurve_simulation/data_raw/frontend_rand_param_batch_lc_gen.py`
- `lightcurve_simulation/data_raw/backend_rand_param_batch_lc_gen.py`
- `lightcurve_simulation/data_raw/frontend_rand_param_lc_gen.py`
- `lightcurve_simulation/data_raw/backend_rand_param_lc_gen.py`

These scripts expand the training distribution by sampling:

- limb-darkening coefficients from a uniform range,
- star-to-megastructure radius ratios from a uniform integer range.

This is how the training set gains variability in stellar profiles and transit scales instead of relying on one fixed physical setup.

## Converting Raw Outputs To `.npy`

The ML scripts expect dense NumPy arrays rather than folders of images or CSV files.

### Shape conversion

- `lightcurve_simulation/data_npy/cnvt_shape_to_npy.py`
- `lightcurve_simulation/data_npy/cnvt_general_shape_to_npy.py`

These scripts:

- load saved shape images,
- stack them into one array,
- threshold them into binary form,
- save a single `.npy` file.

### Light-curve conversion

- `lightcurve_simulation/data_npy/cnvt_lcFlux_to_npy.py`
- `lightcurve_simulation/data_npy/cnvt_general_lcFlux_to_npy.py`
- `lightcurve_simulation/data_npy/cnvt_general_lcTime_to_npy.py`

These scripts:

- read all CSV light curves in a folder,
- resample each curve to a standard length,
- save the collection as one `.npy` array.

In `cnvt_lcFlux_to_npy.py`, the standard light-curve length is `100` samples.

## Dataset Splits

The repository uses separate train, validation, and test locations under `data/`, with most of the currently committed files in `data/*/info/` serving as metadata and experiment notes.

The actual heavy arrays and model artifacts are expected to live outside the repo or in the linked Google Drive.

## What To Read Next

- [model.md](model.md) for how these arrays are consumed by the neural network.
- [training.md](training.md) for the preprocessing added on top of the stored `.npy` files.
