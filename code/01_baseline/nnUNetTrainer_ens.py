"""Deep-ensemble trainer variants for BraTS-GoAT.

Identical to nnU-Net's default trainer except each variant fixes a distinct random seed, so several models
trained on the SAME split (fold 0) differ only by weight initialisation and data ordering. That is a true
deep ensemble: independent seeds on one shared training set, evaluated on that split's held-out fold, so the
held-out cases are unseen by EVERY member. This is the clean vehicle for ensemble uncertainty, unlike the
5-fold CV ensemble whose members trained on overlapping data (see glossary: "Cross-validation ... not a clean
ensemble"; and "Lost in the Folds", arXiv:2605.18329).

Ensemble members for our 3-seed deep ensemble on fold 0:
  member 0 = the existing default-trainer fold 0   (nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/fold_0)
  member 1 = nnUNetTrainer_seed1                    (this file)
  member 2 = nnUNetTrainer_seed2                    (this file)

INSTALL: place this at the TOP LEVEL of nnU-Net's trainer package, NOT in variants/. nnU-Net's trainer
discovery imports every trainer module to find a class by name; from variants/ it recurses into subpackages
and hits primus/ first, whose import pulls in timm -> torchvision and crashes on a broken venv torchvision
("operator torchvision::nms does not exist"). Top-level modules are found in the first pass, before any
subpackage (incl. primus) is imported, so this avoids the crash entirely. On BlueBEAR:
  NNUNET=$(python -c "import nnunetv2, os; print(os.path.dirname(nnunetv2.__file__))")
  cp /path/to/goat-project/code/nnUNetTrainer_ens.py \
     "$NNUNET/training/nnUNetTrainer/nnUNetTrainer_ens.py"
  # verify discovery finds it without crashing on primus:
  python -c "import nnunetv2, os; from nnunetv2.utilities.find_class_by_name import recursive_find_python_class; \
b=os.path.join(os.path.dirname(nnunetv2.__file__),'training','nnUNetTrainer'); \
print(recursive_find_python_class(b,'nnUNetTrainer_seed1','nnunetv2.training.nnUNetTrainer'))"

TRAIN each extra member on fold 0 (same split, planner, plain labels, save softmax):
  nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_seed1 -p nnUNetResEncUNetLPlans --npz
  nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_seed2 -p nnUNetResEncUNetLPlans --npz
"""

import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class _SeededTrainer(nnUNetTrainer):
    """Base: reseed torch/cuda/numpy just before the network is built, so each member starts from a
    different, reproducible initialisation.

    We deliberately do NOT override __init__. nnU-Net's base __init__ records its own kwargs by inspecting
    the signature of self.__init__; a custom (*args, **kwargs) __init__ makes that introspection look up
    'args'/'kwargs' as locals in the base __init__ and raise KeyError: 'args'. Seeding in initialize() is
    sufficient: it runs right before the weights are constructed and the dataloaders are built.
    """

    ens_seed = 0

    def initialize(self):
        s = int(self.ens_seed)
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        np.random.seed(s)
        super().initialize()


class nnUNetTrainer_seed1(_SeededTrainer):
    ens_seed = 1


class nnUNetTrainer_seed2(_SeededTrainer):
    ens_seed = 2
