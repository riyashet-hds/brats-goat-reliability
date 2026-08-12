"""Step 2 of the experiment recipe: overfit a single batch.

Prove a minimal pipeline can memorise one tumour-centred patch (loss -> ~0,
region Dice -> ~1) before spending any GPU. If a tiny net cannot memorise a
handful of voxels, the pipeline is broken. CPU-friendly, disposable, reproducible
from config. Device-agnostic, so it also runs unchanged on a Colab GPU.

Run: python workspace/01_baseline/overfit_single.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")

DATA = Path(r"C:/Users/riya1/Desktop/semester_2/Dissertation/data/train_labeled")
OUT = Path(r"C:/Users/riya1/Desktop/semester_2/Dissertation/data/_audit/overfit")
OUT.mkdir(parents=True, exist_ok=True)
TOOLING = Path(r"C:/Users/riya1/Desktop/semester_2/Dissertation/workspace/research_practice/tooling")
sys.path.insert(0, str(TOOLING))
from plot_style import apply_style, save_fig, REGION_COLORS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

MODS = ["t1n", "t1c", "t2w", "t2f"]  # t1c is index 1

config = dict(
    seed=0, patch=64, in_channels=4, n_classes=4, base_channels=16,
    lr=1e-3, iters=300, log_every=10, n_cases=1, et_min_vox=200,
    device="cuda" if torch.cuda.is_available() else "cpu",
)


# ----------------------------- data -----------------------------
def load_case(cdir: Path):
    cid = cdir.name
    mods = [nib.load(cdir / f"{cid}-{m}.nii.gz").get_fdata(dtype=np.float32) for m in MODS]
    img = np.stack(mods, 0)  # (4, X, Y, Z)
    seg = np.asanyarray(nib.load(cdir / f"{cid}-seg.nii.gz").dataobj).astype(np.int64)
    return img, seg


def crop_centroid(img, seg, p):
    idx = np.argwhere(seg > 0)
    c = idx.mean(0).round().astype(int) if len(idx) else (np.array(seg.shape) // 2)
    starts = [max(0, min(int(c[a] - p // 2), seg.shape[a] - p)) for a in range(3)]
    sl = tuple(slice(starts[a], starts[a] + p) for a in range(3))
    img_c = img[:, sl[0], sl[1], sl[2]]
    seg_c = seg[sl]
    assert img_c.shape == (img.shape[0], p, p, p), img_c.shape
    assert seg_c.shape == (p, p, p), seg_c.shape
    return img_c, seg_c


def znorm(img):
    out = np.zeros_like(img)
    for ch in range(img.shape[0]):
        v = img[ch]; m = v > 0
        if m.sum() > 0:
            out[ch] = np.where(m, (v - v[m].mean()) / (v[m].std() + 1e-8), 0.0)
    return out


def select_cases(n, et_min_vox, seed):
    cases = sorted(p for p in DATA.iterdir() if p.is_dir() and p.name.startswith("BraTS-GoAT-"))
    random.seed(seed); order = cases[:]; random.shuffle(order)
    chosen = []
    for cdir in order:
        seg = np.asanyarray(nib.load(cdir / f"{cdir.name}-seg.nii.gz").dataobj).astype(np.int64)
        vals = set(np.unique(seg).tolist())
        if {1, 2, 3} <= vals and int((seg == 3).sum()) >= et_min_vox:
            chosen.append(cdir.name)
            if len(chosen) >= n:
                break
    return chosen


# ----------------------------- model -----------------------------
class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout), nn.ReLU(inplace=True),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class TinyUNet3D(nn.Module):
    """3-level 3D U-Net. patch must be divisible by 4."""

    def __init__(self, cin=4, cout=4, base=16):
        super().__init__()
        self.e1 = DoubleConv(cin, base)
        self.e2 = DoubleConv(base, base * 2)
        self.e3 = DoubleConv(base * 2, base * 4)
        self.pool = nn.MaxPool3d(2)
        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2)
        self.d2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2)
        self.d1 = DoubleConv(base * 2, base)
        self.out = nn.Conv3d(base, cout, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        d2 = self.d2(torch.cat([self.up2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


# ----------------------------- loss + metric -----------------------------
def dice_ce_loss(logits, target):
    ce = F.cross_entropy(logits, target)
    probs = F.softmax(logits, 1)
    oh = F.one_hot(target, probs.shape[1]).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    inter = (probs * oh).sum(dims)
    dice = (2 * inter + 1e-5) / (probs.sum(dims) + oh.sum(dims) + 1e-5)
    return ce + (1 - dice[1:].mean())  # foreground classes only


def region_dice(pred, target):
    def d(a, b):
        a, b = a.bool(), b.bool()
        s = a.sum().item() + b.sum().item()
        return (2 * (a & b).sum().item() / s) if s > 0 else 1.0
    wt = d(pred > 0, target > 0)
    tc = d((pred == 1) | (pred == 3), (target == 1) | (target == 3))
    et = d(pred == 3, target == 3)
    return wt, tc, et


# ----------------------------- run -----------------------------
def main():
    torch.manual_seed(config["seed"]); np.random.seed(config["seed"])
    dev = torch.device(config["device"])
    p = config["patch"]

    case_ids = select_cases(config["n_cases"], config["et_min_vox"], config["seed"])
    config["case_ids"] = case_ids
    print("cases:", case_ids, "| device:", config["device"], "| patch:", p)

    imgs, segs = [], []
    for cid in case_ids:
        img, seg = load_case(DATA / cid)
        img, seg = crop_centroid(img, seg, p)
        imgs.append(znorm(img)); segs.append(seg)
    x = torch.from_numpy(np.stack(imgs)).float().to(dev)   # (B,4,p,p,p)
    y = torch.from_numpy(np.stack(segs)).long().to(dev)    # (B,p,p,p)
    print("batch:", tuple(x.shape), "| label values:", torch.unique(y).tolist())

    model = TinyUNet3D(config["in_channels"], config["n_classes"], config["base_channels"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])

    hist = {"iter": [], "loss": [], "WT": [], "TC": [], "ET": []}
    for it in range(1, config["iters"] + 1):
        model.train()
        loss = dice_ce_loss(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if it == 1 or it % config["log_every"] == 0:
            model.eval()
            with torch.no_grad():
                pred = model(x).argmax(1)
            ds = [region_dice(pred[b], y[b]) for b in range(pred.shape[0])]
            wt, tc, et = np.mean(ds, 0)
            hist["iter"].append(it); hist["loss"].append(loss.item())
            hist["WT"].append(wt); hist["TC"].append(tc); hist["ET"].append(et)
            print(f"  iter {it:4d}  loss {loss.item():.4f}  WT {wt:.3f}  TC {tc:.3f}  ET {et:.3f}")

    wt, tc, et = hist["WT"][-1], hist["TC"][-1], hist["ET"][-1]
    # Success for an overfit test = the net memorised the batch, i.e. region Dice -> ~1.
    # Absolute loss is NOT the gate: soft-Dice+CE floors above 0 even at a near-perfect
    # hard prediction (softmax never saturates to 1), so we judge on Dice plus a strong
    # loss drop, not an arbitrary loss threshold.
    loss_drop = hist["loss"][-1] < 0.25 * hist["loss"][0]
    passed = min(wt, tc, et) >= 0.97 and loss_drop
    verdict = "PASS" if passed else "FAIL"

    # --- figures (house style) ---
    apply_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(hist["iter"], hist["loss"], color="#000000")
    a1.set_xlabel("iteration"); a1.set_ylabel("Dice+CE loss"); a1.set_title("Training loss")
    for r in ("WT", "TC", "ET"):
        a2.plot(hist["iter"], hist[r], label=r, color=REGION_COLORS[r])
    a2.axhline(0.95, ls="--", color="#888888", lw=1)
    a2.set_xlabel("iteration"); a2.set_ylabel("training Dice"); a2.set_ylim(0, 1.02)
    a2.set_title("Per-region Dice on the fixed batch"); a2.legend()
    fig.suptitle(f"Overfit single batch — {verdict}  (WT {wt:.2f} / TC {tc:.2f} / ET {et:.2f})")
    save_fig(fig, "curve", outdir=str(OUT), config=config)

    # pred vs GT on the mid-tumour slice of the first case
    model.eval()
    with torch.no_grad():
        pred0 = model(x).argmax(1)[0].cpu().numpy()
    gt0 = y[0].cpu().numpy()
    z = int(np.argmax([(gt0[:, :, k] > 0).sum() for k in range(gt0.shape[2])]))
    t1c = x[0, 1].cpu().numpy()
    fig2, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, mask, name in ((axes[0], gt0, "ground truth"), (axes[1], pred0, "prediction")):
        ax.imshow(np.rot90(t1c[:, :, z]), cmap="gray")
        ax.imshow(np.rot90(np.ma.masked_where(mask[:, :, z] == 0, mask[:, :, z])),
                  cmap="jet", alpha=0.5, vmin=1, vmax=3)
        ax.set_title(name); ax.axis("off")
    fig2.suptitle(f"{case_ids[0]}  z={z}  (1=NCR 2=ED 3=ET)")
    save_fig(fig2, "pred_vs_gt", outdir=str(OUT), config=config)

    # --- records ---
    result = {
        "verdict": verdict, "final_loss": hist["loss"][-1],
        "final_dice": {"WT": wt, "TC": tc, "ET": et},
        "case_ids": case_ids, "config": config,
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    (OUT / "result.txt").write_text(
        f"{verdict}\nfinal loss {hist['loss'][-1]:.4f}\n"
        f"WT {wt:.3f}  TC {tc:.3f}  ET {et:.3f}\ncases {case_ids}\n"
    )
    print(json.dumps(result, indent=2))
    print(f"saved figures + records to {OUT}")


if __name__ == "__main__":
    main()
