# Inference container

Docker image used for the BraTS-GoAT 2026 Task 3 submission: a 5-fold nnU-Net v2 ensemble
(ResEnc-L, 3d_fullres). Model weights are not included in this repository.

## Input and output

- `/input` (read-only): one folder per case, each holding the four modalities
  `*-t1n.nii.gz`, `*-t1c.nii.gz`, `*-t2w.nii.gz`, `*-t2f.nii.gz`.
- `/output`: one prediction per case, written flat as `<caseID>.nii.gz`, with the same geometry as
  the input. Labels: 1 = necrotic core, 2 = oedema, 3 = enhancing tumour.
- No network access is needed at runtime.

## Build

Place the trained model so this path exists, then build:

```
docker/model/Dataset501_BraTSGoAT/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/
    plans.json  dataset.json  fold_0/ ... fold_4/   (each with checkpoint_final.pth)
```

```bash
docker build -t brats-goat:latest docker/
```

## Run

```bash
docker run --rm --network none --gpus all \
  -v /path/to/input:/input:ro -v /path/to/output:/output \
  brats-goat:latest
```

For a quick CPU check on one or two cases, add `--env NNUNET_DEVICE=cpu --env NNUNET_FOLDS="0"`.

## Settings

- Test-time mirroring is off by default (`NNUNET_DISABLE_TTA=1`). It costs about 8x inference time
  for a small accuracy gain. Without it, the 451-case validation set ran in 15 min 46 s on one A100,
  and the container matches the configuration behind the reported leaderboard result.
- nnU-Net is pinned to 2.8.0, the version the model was trained with.
