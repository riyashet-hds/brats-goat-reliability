# Docker build/run notes

Container for BraTS-GoAT Task 3: 5-fold nnU-Net ensemble. Full context in
`../SUBMISSION_MASTER_PROMPT.md`; term definitions in `../glossary_submission.md`.

## 1. Bring the model in (copy, never move the originals)

From BlueBEAR, copy the trained 5-fold results into `model/` so this exact path exists:

```
docker/model/Dataset501_BraTSGoAT/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/
    plans.json  dataset.json  fold_0/  fold_1/  fold_2/  fold_3/  fold_4/
```

Each `fold_X/` needs `checkpoint_final.pth`. From Windows PowerShell (cd into this `docker/` folder first,
so scp does not misread the `C:` drive letter as a hostname):

```
cd "C:\Users\riya1\Desktop\semester_2\Dissertation\workspace\06_submission\docker"
scp -r your-username@bluebear.bham.ac.uk:/path/to/goat-project/nnUNet_results/Dataset501_BraTSGoAT ./model/
```

(Only the `nnUNetTrainer__...__3d_fullres` config is needed; you can delete other configs from the copy to
shrink the image. Keep `plans.json`, `dataset.json`, and the five `fold_X/checkpoint_final.pth`.)

## 2. Build

```
cd "C:\Users\riya1\Desktop\semester_2\Dissertation\workspace\06_submission"
docker build -t brats-goat:latest docker/
```

If the base image tag fails to pull, edit the `ARG BASE=` line in `Dockerfile` to a tag that exists
(matching BlueBEAR's torch 2.7.1 / CUDA 12.6 is ideal).

## 3. Tier-1 CPU smoke test (laptop, correctness only)

Put 1-2 copied GoAT cases under `../test/input/<caseID>/` (each with its 4 `*-t1n/-t1c/-t2w/-t2f.nii.gz`).
Then, from `06_submission/`:

```
docker run --rm --network none \
  --env NNUNET_DEVICE=cpu \
  --volume "$PWD/test/input":/input:ro \
  --volume "$PWD/test/output":/output:rw \
  --memory=16g --shm-size=8g \
  brats-goat:latest
python test/check_outputs.py test/input test/output
```

CPU inference is slow (minutes to tens of minutes per case); 1-2 cases is enough to prove the I/O contract.
`check_outputs.py` must report every case OK (flat naming + geometry match).

## 4. Push + GPU test + submit

See `../SUBMISSION_MASTER_PROMPT.md` steps 5-7 (Synapse push, BlueBEAR Apptainer A100 timing test, submit).
