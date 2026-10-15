# Data preparation and training

| Script | Purpose |
|---|---|
| `inspect_data.py`, `inspect_segs_all.py` | Data audit: missing modalities, shapes, label values, sub-region presence |
| `overfit_single.py`, `patch_sampler_test.py` | Pipeline checks before full training (overfit one batch; data-loader test) |
| `convert_goat_to_nnunet.py` | Converts BraTS-GoAT cases to nnU-Net v2 format (labels kept as {0,1,2,3}) |
| `colab_nnunet.py` | Small-subset nnU-Net check in Google Colab (run cell by cell) |
| `nnunet_env.sh`, `download.slurm`, `preprocess.slurm` | Environment, data download and preprocessing on a SLURM cluster |
| `train_fold0.slurm`, `train_folds1-4.slurm` | 5-fold nnU-Net training (one A100 per fold) |
| `nnUNetTrainer_ens.py`, `train_ensemble.slurm` | Seeded trainers for the 3-member deep ensemble on fold 0 |

The run order is in the main README. Set `GOAT_ROOT` to your project root first.
