# Model

The main model predicts a 2D occulting shape from a 1D transit light curve.

Primary implementation:

- `ml_training/ml_train_lightcurve_unf_dist_LDC_size.py`

## Learning Task

- Input: one processed light curve.
- Output: one 2D image-like array representing the inferred opacity map of the transiting object.

This is a supervised regression problem trained with paired synthetic examples.

## Input Representation

The training script expects each light curve to be:

1. vertically normalized to `[0, 1]`,
2. padded with flat out-of-transit regions,
3. horizontally rescaled through interpolation to a standard length,
4. optionally perturbed with Gaussian noise.

The final training input length used by the script is `120`.

## Output Representation

Target shapes are loaded from `.npy` files and converted into opacity maps:

- object pixels become `1`,
- background pixels become `0`.

The output resolution is determined from the training shape arrays. In practice the code treats the target as a square image and predicts a full `END x END` array.

## Architecture

The network is a hybrid 1D-to-2D CNN:

1. `Input(shape=(START,))`
2. reshape to `(START, 1)`
3. `BatchNormalization`
4. two `Conv1D(16)` layers
5. `MaxPool1D`
6. two `Conv1D(32)` layers
7. `MaxPool1D`
8. two `Conv1D(64)` layers
9. `MaxPool1D`
10. `Flatten`
11. two `Dense(256)` layers
12. `Dense(END**2)`
13. reshape to `(END, END, 1)`
14. `Conv2D(32)`, `Conv2D(32)`, `Conv2D(16)`, `Conv2D(1)`
15. reshape back to `(END, END)`

Conceptually, the model:

- encodes the 1D transit pattern with convolutional layers,
- projects that latent representation into a 2D image space,
- refines the reconstructed image with 2D convolutions.

## Loss And Optimization

The training script compiles the model with:

- optimizer: Adam
- learning rate: `1e-4`
- loss: mean squared error (`mse`)

This makes the training objective a pixelwise reconstruction problem.

## Strengths And Limitations

Strengths:

- directly models the end task from light curve to image,
- supports variable transit appearances through preprocessing and augmentation,
- can be tested on synthetic and external light-curve sources.

Limitations:

- the mapping from 1D light curve to 2D shape is not unique,
- the training data distribution strongly determines what shapes can be reconstructed well,
- preprocessing choices such as scaling and padding are baked into the learned behavior,
- the code is currently experiment-oriented rather than modular.

## Related Files

- `ml_training/ml_inference_lc2shape.py`
- `ml_training/ml_train_lightcurve_unf_dist_LDC_size.ipynb`
- `ml_training/Google_Colab_Codes/megastructure_ml_model_training.ipynb`
