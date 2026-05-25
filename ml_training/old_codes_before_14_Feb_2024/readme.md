This folder is an archive of older training, testing, and fitting experiments that predate the later consolidated workflow.

## What Is In Here

- early model variants with and without noise,
- notebooks exploring different limb-darkening setups,
- Kepler overlap and noise-injection experiments,
- evaluation notebooks such as predicted-shape MSE checks,
- a small `tutorial/` area for related fitting workflows.

## Representative Files

- `ML_model_cyberplanet_v3_noise.ipynb`
  - Early noisy-model experiment.
- `ML_model_cyberplanet_v4_noise.ipynb`
  - Training with SNR sampled from a range.
- `ML_model_v5_noise_nine_LDCs-training_only.ipynb`
  - Training on multiple limb-darkening configurations.
- `ML_model_v5_noise_nine_LDCs-testing_only.ipynb`
  - Testing the corresponding multi-LDC model.
- `compare_ml_model_snr_v1.ipynb`
  - Compares prediction quality across different SNRs.
- `calc_MSE_predict_shapes.ipynb`
  - Measures reconstruction error.

## How To Treat This Folder

- Use it as historical context, not as the default starting point.
- Expect duplicated ideas, one-off experiments, and older assumptions.
- Prefer the active documentation in `docs/` and the newer files in `ml_training/` unless you specifically need experiment history.
