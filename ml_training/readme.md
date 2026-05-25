This folder contains the model training and inference code for reconstructing occulting shapes from transit light curves.

## Main Files

- `ml_train_lightcurve_unf_dist_LDC_size.py`
  - Main standalone training script.
  - Loads `.npy` datasets, preprocesses them, defines the TensorFlow model, trains it, and saves outputs.
- `ml_inference_lc2shape.py`
  - Main standalone inference script.
  - Loads a trained model, preprocesses input light curves, predicts shapes, and saves comparison plots.
- `Google_Colab_Codes/`
  - Notebook versions of the final workflow used for training and several inference case studies.
- `old_codes_before_14_Feb_2024/`
  - Archived experimental code kept for reference.

## Training Summary

The active training workflow:

1. loads train and validation `.npy` datasets,
2. converts target images into opacity maps,
3. vertically normalizes light curves,
4. pads and horizontally rescales them,
5. adds synthetic Gaussian noise,
6. trains a hybrid 1D-to-2D convolutional model with MSE loss.

## Inference Summary

Inference loads a saved Keras model and applies a matching preprocessing flow to new light curves before predicting a 2D shape.

The repository includes inference experiments for:

- synthetic `EightBitTransit` light curves,
- BATMAN analytic planet light curves,
- Kepler light curves,
- exocomet-like signals.

## Recommended Entry Points

- Script-based workflow: `ml_train_lightcurve_unf_dist_LDC_size.py` and `ml_inference_lc2shape.py`
- Notebook-based workflow: `Google_Colab_Codes/megastructure_ml_model_training.ipynb`

## Notes

- Most files are experiment runners rather than reusable modules.
- Many scripts still contain hard-coded paths from the original environment.
- The preprocessing used during training is essential for good inference results.

For the detailed explanations, see:

- [../docs/model.md](../docs/model.md)
- [../docs/training.md](../docs/training.md)
- [../docs/inference.md](../docs/inference.md)
