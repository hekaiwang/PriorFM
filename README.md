# PriorFM

Code and checkpoints for **Prior-Guided Flow Matching for Missing-Modality MRI Synthesis**.

## Reproduction

```bash
conda create -n priorfm python=3.10 -y
conda activate priorfm
pip install -r environment/requirements-minimal.txt
cd repository
```

Prepare the datasets with the scripts below. Run each script with `--help` and
set `data_args.pickle_path` and `data_args.shared_cache_root` in the matching config.
The default raw-data roots are under `repository/datasets/raw/`; override
`--source-root` when the native datasets are stored elsewhere.

| Dataset | Preparation pipeline | Training config |
|---|---|---|
| BraTS2021 | `scripts/prepare_brats2021.py` -> `scripts/build_brats2021_dataset.py` | `configs/brats2021_train.yaml` |
| CHAOS | `scripts/prepare_chaos.py` | `configs/chaos_train.yaml` |
| Diff5T | `scripts/prepare_diff5t_t1_t2.py` -> `scripts/build_diff5t_dataset.py` | `configs/diff5t_train.yaml` |

Training entry:

```bash
python -m priorfm.scripts.train_ddp --config_path <config>
```

## Dataset format and splits

Aligned subject volumes use:

```text
subjects/<subject_id>/
  <subject_id>_<modality>.nii.gz
  <subject_id>_seg.nii.gz
```

After dataset-specific alignment, foreground intensities are clipped to the
`[0.5, 99.5]` percentiles, min-max normalized to `[0,1]`, and center-padded
without further resampling. Diff5T aligns T1/T2 to the DWI-mask geometry. The
model uses three adjacent axial slices and predicts the center slice.

| Dataset | Modalities | Subject split | Axial slices | Padded size |
|---|---|---|---|---|
| BraTS2021 | `t1`, `t1ce`, `t2`, `flair` | released fold 0: 1,000 train / 251 validation | 155,000 / 38,905 | 192x224 |
| CHAOS | `t1in`, `t1out` | fold 0 of 5: 32 train / 8 validation | 1,014 / 286 | 400x400 |
| Diff5T | `t1`, `t2` | fixed; 40 train / 10 test | 10,290 / 2,210 | 256x288 |

All splits use seed 42. Split files are in `repository/splits/paper_protocol/`.

## Weights

Download the checkpoints from [Hugging Face](https://huggingface.co/wanghekai/priorfm-checkpoints/tree/main):

```bash
pip install -U huggingface_hub
hf download wanghekai/priorfm-checkpoints --local-dir weights/best_weight
sha256sum -c weights/checksums.sha256
```

| Dataset | Checkpoint |
|---|---|
| BraTS2021 | `weights/best_weight/brats2021_epoch0066_checkpoint_snapshot_latest_model.pth` |
| CHAOS | `weights/best_weight/chaos_latest_model_epoch0100.pth` |
| Diff5T | `weights/best_weight/diff5t_epoch0095_inference_weights.pth` |

## Inference

| Dataset | Config | Split |
|---|---|---|
| BraTS2021 | `configs/brats2021_train.yaml` | `valid` |
| CHAOS | `configs/chaos_train.yaml` | `valid` |
| Diff5T | `configs/diff5t_train.yaml` | `test` |

Run from `repository/`:

```bash
python -m priorfm.scripts.evaluate_checkpoint_bundle \
  --checkpoint_path ../weights/best_weight/<checkpoint>.pth \
  --config_path <config> \
  --split <split> \
  --num_steps 10 \
  --output_dir ../outputs/<dataset>
```

For `[0,1]` data, `MSE = 10^(-PSNR/10)`. The paper reports SSIM in percentage
and MSE scaled by `x10^2`.

Portable NPZ inference, after the repository commands above:

```bash
cd ../tools/portable_inference
python scripts/infer.py \
  --config configs/brats2021.yaml \
  --checkpoint ../../weights/best_weight/brats2021_epoch0066_checkpoint_snapshot_latest_model.pth \
  --input input_modalities.npz \
  --sources t1,t2 --target flair \
  --output generated_flair.npy
```
