This folder contains the final Colab notebook workflow used in the project.

## Primary Notebook

- `megastructure_ml_model_training.ipynb`
  - Main notebook for the final training pipeline.

## Inference Notebooks

- `eightbittransit_test_lc_inference.ipynb`
  - Inference on synthetic light curves generated from the same simulation family as the training data.
- `batman_lc_inference.ipynb`
  - Inference on analytic planet transit curves created with BATMAN.
- `kepler_lc_inference.ipynb`
  - Inference experiments on Kepler light curves.
- `exocomet_lc_inference.ipynb`
  - Inference on exocomet-like transit signals.

## When To Use This Folder

Use these notebooks when you want:

- the final experiment flow captured in a shareable notebook format,
- interactive plotting and inspection,
- reference implementations for the paper or thesis results.

Use the `.py` files in the parent `ml_training/` folder when you want a script-oriented workflow outside Colab.
