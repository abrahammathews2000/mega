# Training

The active standalone training script is:

- `ml_training/ml_train_lightcurve_unf_dist_LDC_size.py`

The final notebook-based workflow used by the project is in:

- `ml_training/Google_Colab_Codes/megastructure_ml_model_training.ipynb`

## Inputs

The script loads:

- training light curves from a `.npy` file,
- training shapes from a `.npy` file,
- validation light curves from a `.npy` file,
- validation shapes from a `.npy` file.

Before training, it checks that the number of light curves matches the number of shapes in each split.

## Preprocessing Steps

The training script performs several important transformations.

### 1. Convert shapes to opacity maps

Loaded images are normalized and remapped so that:

- object pixels are `1`,
- background pixels are `0`.

### 2. Vertical scaling of light curves

Each light curve is normalized independently:

`(lc - min(lc)) / (max(lc) - min(lc))`

This removes absolute depth scaling and emphasizes transit morphology.

### 3. Extend the curves with flat regions

The script inserts the normalized 100-sample light curve into a larger flat array filled with ones.

This creates explicit out-of-transit regions around the dip before later rescaling.

### 4. Horizontal scaling

The script estimates the dip region and interpolates it to a fixed output length of `120`.

This aims to reduce variation caused by different transit durations and object sizes, so the model focuses more on shape-dependent morphology.

### 5. Add synthetic noise

Gaussian noise is added using a random SNR drawn uniformly between `50` and `500`.

This serves as data augmentation and makes the model less brittle to small perturbations.

## Dataset Pipeline

TensorFlow `Dataset` objects are created for train and validation splits with:

- caching,
- shuffling for training,
- batching,
- prefetching.

The script uses a batch size of `100`.

## Training Configuration

- loss: `mse`
- optimizer: Adam
- initial compile learning rate: `0.0001`
- manual learning-rate scheduler: decay by a factor of `0.5` every `20` epochs
- early stopping patience: `30`
- checkpointing: weights saved every epoch

The current checked-in script sets `no_epochs = 3`, which looks like a reduced test value rather than the full research training duration.

## Outputs

The training script saves:

- the trained `.h5` model,
- checkpoint weights,
- loss history plot,
- diagnostic plots of sampled training and validation light curves.

## Practical Caveats

- Paths are hard-coded to the original experiment environment.
- The script is interactive and stops unless the user types `y`.
- Configuration is embedded in the file instead of passed via arguments.
- The preprocessing done at training time must be matched closely during inference.

## Suggested Reading

- [model.md](model.md) for architecture details.
- [inference.md](inference.md) for how the saved model is used later.
