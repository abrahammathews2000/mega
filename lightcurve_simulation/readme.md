This folder contains the data-generation side of the project: shape creation, light-curve simulation, and conversion utilities.

## Subfolders

- `data_raw/`: scripts that create shapes or simulate raw light curves, usually saving PNGs or CSV files.
- `data_npy/`: scripts that convert raw outputs into `.npy` arrays for ML workflows.
- `data_kepler/`: utilities related to Kepler light-curve downloads.

## Main Workflow

1. Generate shape images with the Bezier-based tools in `data_raw/`.
2. Convert those images into binary arrays when needed.
3. Simulate transit light curves with `EightBitTransit`.
4. Convert raw CSV light curves into fixed-length NumPy arrays.

## Where To Look First

- `data_raw/create_shapes.py`: batch shape generation.
- `data_raw/pll_create_8bit_lc.py`: light curves for one `.npy` shape file with fixed parameters.
- `data_raw/frontend_rand_param_batch_lc_gen.py`: batched training-set simulation with randomized limb darkening and size ratios.
- `data_npy/cnvt_shape_to_npy.py`: convert shape images into `.npy`.
- `data_npy/cnvt_lcFlux_to_npy.py`: convert raw light-curve CSV files into `.npy`.

For a fuller explanation of the pipeline, see [../docs/data-generation.md](../docs/data-generation.md).
