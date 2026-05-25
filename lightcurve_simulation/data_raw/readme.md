This folder contains the raw-data creation scripts used before model training.

## Core Responsibilities

- create arbitrary transiting shapes,
- simulate transit light curves from those shapes,
- vary physical parameters such as limb darkening and relative size,
- save raw outputs as images or CSV files.

## Key Scripts

### Shape generation

- `create_a_shape.py`
  - Defines `ShapeGen`, the Bezier-based shape generator.
  - Saves filled grayscale PNG silhouettes.
- `create_shapes.py`
  - Batch runner for generating many shapes across parameter sweeps.

### Light-curve simulation for one shape array

- `pll_create_8bit_lc.py`
  - Entry point for generating light curves from one `.npy` file of shapes.
  - Lets you choose fixed limb-darkening coefficients and star-to-megastructure ratios.
- `pll_lc_curve_generator.py`
  - Backend class that loads shapes, converts them to opacity maps, pads them, and calls `EightBitTransit`.

### Randomized-parameter simulation for train/validation/test sets

- `frontend_rand_param_batch_lc_gen.py`
  - Frontend for batched training-shape folders.
  - Randomizes limb-darkening coefficients and star-to-megastructure ratios.
- `backend_rand_param_batch_lc_gen.py`
  - Backend worker class for the batched training workflow.
- `frontend_rand_param_lc_gen.py`
  - Frontend for one-file validation or test shape sets.
- `backend_rand_param_lc_gen.py`
  - Backend for randomized simulation when shapes live in a single `.npy` file.

## Supporting Utilities

- `cnvt_rgb_to_gray.py`: convert saved images to grayscale.
- `flip_image.py`, `rotate_image.py`: image transformation helpers.
- `plot_circle.py`, `plot_ellipse.py` and notebooks: shape visualization and sanity checks.
- `planet_oblate_lc_generator.py`, `pll_planet_oblate_lc_gen_class.py`: specialized planet-like light-curve experiments.

## Notes For New Contributors

- Most scripts require editing file paths before running.
- Several scripts ask for confirmation interactively.
- Parallel light-curve generation uses `ProcessPoolExecutor`, which is helpful for large simulation batches but can be heavy on local resources.

See [../../docs/data-generation.md](../../docs/data-generation.md) for the end-to-end explanation.
