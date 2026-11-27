Training-only stand-in for the `omnigibson` package (POC, 18 Nov 2026).

Comet's training data loader (openpi-comet src/behavior/learning/datas/dataset.py) imports helpers from
`omnigibson.learning.utils`, which BEHAVIOR removed after v3.7.2, and the Comet venv has no OmniGibson.
`train_poc5.py` puts this folder first on sys.path (training process only; the sim is unaffected).

- learning/utils/{eval_utils,lerobot_utils,obs_utils}.py: unmodified BEHAVIOR-1K v3.7.2 files (the version the
  2025 demos and Comet were made with; its PROPRIOCEPTION_INDICES index the demos' 256-dim state).
- utils/transform_utils.py: BEHAVIOR main's file.
- Stubs (only reached by depth/segmentation/HDF5/credential paths, which RGB training does not use):
  learning/utils/dataset_utils.py, utils/{python_utils,constants,ui_utils}.py, h5py.py.
