# BraTS-GoAT Task 3 — 5-fold nnU-Net ensemble inference container.
# Build (from the repository root):  docker build -t brats-goat:latest docker/
#
# The base must carry CUDA <= 13.0 (challenge limit for Tasks 1-3). This tag is a sensible default;
# if it fails to pull, swap it for one that exists (e.g. torch 2.7.1 / CUDA 12.6, matching the training environment).
ARG BASE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
FROM ${BASE}

# nnU-Net version pinned to the one the model was trained with (checkpoint compatibility).
RUN pip install --no-cache-dir nnunetv2==2.8.0

# nnU-Net reads the model from nnUNet_results; raw/preprocessed are unused at inference but set to
# writable temp paths so env init never complains.
ENV nnUNet_results=/opt/nnunet_results \
    nnUNet_raw=/tmp/nnunet_raw \
    nnUNet_preprocessed=/tmp/nnunet_preprocessed \
    MKL_THREADING_LAYER=GNU

# Test-time mirroring OFF for the ranked submission. Belt and braces: predict.py also defaults this to 1,
# because the organisers run the image with no env overrides. Mirroring costs ~8x inference for a small
# accuracy gain, and evaluation is on an A10G (slower than the A100 we timed on) under a 12 h cap.
ENV NNUNET_DISABLE_TTA=1

# The trained 5-fold model. docker/model/ must contain:
#   Dataset501_BraTSGoAT/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/{plans.json,dataset.json,fold_0..4}
COPY model/ /opt/nnunet_results/
COPY predict.py /opt/predict.py

ENTRYPOINT ["python", "/opt/predict.py"]
