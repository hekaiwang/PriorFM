# PriorFM source

This directory contains the BraTS2021, CHAOS, and Diff5T implementation.

```bash
python -m priorfm.scripts.train_ddp --help
python -m priorfm.scripts.evaluate_checkpoint_bundle --help
```

Dataset preparation scripts are under `scripts/`, and released subject splits
are under `splits/paper_protocol/`. Run commands from this directory and see the
top-level `README.md` for the dataset format, configs, weights, and inference
commands.
