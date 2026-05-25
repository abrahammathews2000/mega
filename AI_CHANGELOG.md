# AI_CHANGELOG.md

## [2026-05-25]

### Added
- Added `docs/README.md` as a central documentation index for the codebase.
- Added `docs/data-generation.md` to explain synthetic shape creation, light-curve simulation, and dataset assembly.
- Added `docs/model.md` to document the neural-network architecture and I/O conventions.
- Added `docs/training.md` to document preprocessing, training flow, and saved artifacts.
- Added `docs/inference.md` to document prediction workflows and inference notebooks.
- Added `AI_CHANGELOG.md` to track AI-authored repository updates.

### Modified
- Rewrote the top-level `README.md` to give a clear project overview, workflow map, and onboarding path.
- Rewrote `lightcurve_simulation/readme.md` to describe the simulation pipeline and main entry points.
- Rewrote `lightcurve_simulation/data_raw/readme.md` to document shape-generation and raw light-curve scripts.
- Rewrote `lightcurve_simulation/data_npy/readme.md` to explain conversion scripts and data conventions.
- Rewrote `ml_training/readme.md` to explain training, inference, and the active entry points.
- Rewrote `ml_training/Google_Colab_Codes/README.md` to clarify the role of the final notebooks.
- Rewrote `ml_training/old_codes_before_14_Feb_2024/readme.md` to frame the folder as archival experiment history.

### Fixed
- Fixed unclear onboarding by linking high-level concepts directly to the scripts that implement them.
- Fixed documentation gaps around data generation, model design, training preprocessing, and inference expectations.
- Fixed inconsistent repository orientation for new contributors by adding a recommended reading order.

### Notes
- Documentation reflects the current research-style codebase, including its hard-coded path assumptions and interactive runner scripts.
- No source-code behavior was changed in this pass; the cleanup focused on structure and explanation.
