# Training records

`brats2021/`, `chaos/`, and `diff5t/` contain epoch-level metric histories from
the three released training runs. Checkpoint path indexes and duplicated config
snapshots are intentionally omitted.

The JSONL files retain training-internal raw MSE. Final paper-style evaluation
reports MSE as `10^(-PSNR/10)`. The available BraTS history covers epochs 1–100.
