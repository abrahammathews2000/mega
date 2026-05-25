This folder contains conversion scripts that turn raw images and CSV light curves into NumPy arrays suitable for model training and inference.

## Why This Folder Exists

The ML code expects compact `.npy` datasets rather than many separate files on disk. These scripts standardize shape arrays and light-curve lengths so later stages can load data efficiently.

## Key Scripts

### Shape conversion

- `cnvt_shape_to_npy.py`
  - Converts folders of Bezier-generated shape images into one `.npy` file.
- `cnvt_general_shape_to_npy.py`
  - Similar conversion flow for more general shape datasets.

### Light-curve conversion

- `cnvt_lcFlux_to_npy.py`
  - Converts a folder of CSV light curves into a single `.npy` array.
  - Resamples each light curve to a standard length of `100`.
- `cnvt_general_lcFlux_to_npy.py`
  - Variant for more general light-curve datasets.
- `cnvt_general_lcTime_to_npy.py`
  - Stores matching time arrays when needed.

### Dataset assembly

- `combine_all_shapes.py`
  - Concatenates multiple shape `.npy` files.
- `combine_all_lc.py`
  - Concatenates multiple light-curve `.npy` files.
- `divide_npy_batches.py`
  - Splits arrays into batches for downstream processing.

### Visualization and analysis

- `plot_lc.ipynb`
  - Used for plotting simulated light curves, comparing limb-darkening cases, and related checks.

## Important Conventions

- Shape arrays are thresholded into binary images.
- Light curves are resampled to a fixed length before training.
- The training code later applies additional normalization and scaling, so `.npy` conversion is necessary but not the final preprocessing step.

See [../../docs/data-generation.md](../../docs/data-generation.md) and [../../docs/training.md](../../docs/training.md) for the full pipeline context.
