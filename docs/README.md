# Documentation

This folder explains the end-to-end workflow used in the repository.

## Guides

- [data-generation.md](data-generation.md): how synthetic shapes and light curves are created and stored.
- [model.md](model.md): the neural-network architecture and input/output conventions.
- [training.md](training.md): dataset preparation, preprocessing, training, and saved artifacts.
- [inference.md](inference.md): how the trained model is applied to simulated and observational-style light curves.

## Project Summary

The central research idea is to infer a 2D occulting shape from the 1D transit signal it produces. The repository approaches that by generating many synthetic examples, training a supervised model on paired light curves and opacity maps, and then testing the model on both simulated and external light-curve sources.

## Workflow Map

1. Generate or collect shape images.
2. Convert images into binary arrays.
3. Simulate transit light curves with `EightBitTransit`.
4. Convert raw CSV outputs into fixed-length NumPy arrays.
5. Train the reconstruction model.
6. Run inference and visualize predicted shapes.

## Important Practical Notes

- The scripts are research scripts, not a packaged Python module.
- Most run configurations are controlled by editing variables near the top or bottom of each file.
- Many paths still point to the original author’s filesystem and should be updated before running locally.
- Several folders contain both active code and historical experiments; the docs below call out which files are the main entry points.
