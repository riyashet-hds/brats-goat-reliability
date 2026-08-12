"""Minimal data-loader + patch-sampler test (pre-Colab pipeline check).

Step 2 proved the model fits one fixed patch. This exercises the data-FEEDING
path that Step 2 never touched: many cases loaded, random + foreground-balanced
patch extraction with edge handling, multi-case batch collation, and throughput.
The key guarantee is part 3: overfit a frozen multi-case batch drawn THROUGH the
sampler, which proves the whole feed -> collate -> fit path, not just the model.

Deliberately minimal (no augmentation, num_workers=0, train-only); nnU-Net brings
its own loader later. Reuses the verified Step-2 components.

Run: python workspace/01_baseline/patch_sampler_test.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")

BASE = Path(r"C:/Users/riya1/Desktop/semester_2/Dissertation/workspace/01_baseline")
sys.path.insert(0, str(BASE))
from overfit_single import (  # noqa: E402  (reuse, do not re-implement)
    load_case, znorm, TinyUNet3D, dice_ce_loss, region_dice, MODS, select_cases, DATA,
)
TOOLING = Path(r"C:/Users/riya1/Desktop/semester_2/Dissertation/workspace/research_practice/tooling")
sys.path.insert(0, str(TOOLING))
from plot_style import apply_style, save_fig, REGION_COLORS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(r"C:/Users/riya1/Desktop/semester_2/Dissertation/data/_audit/sampler")
OUT.mkdir(parents=True, exist_ok=True)

config = dict(
    seed=0, n_cases=4, patch=64, p_foreground=0.5,
    batch_size=3, patches_per_epoch=24, iters=300, lr=1e-3, log_every=10,
    sanity_draws=8, et_min_vox=200,
    device="cuda" if torch.cuda.is_available() else "cpu",
)


def sample_patch(img, seg, patch, rng, p_foreground):
    """Draw one patch; foreground-centred with prob p_foreground, else random.
    Clamps the start so the patch always stays in bounds (edge handling)."""
    shape = seg.shape
    if rng.random() < p_foreground and bool((seg > 0).any()):
        fg = np.argwhere(seg > 0)
        c = fg[rng.integers(len(fg))]
        starts = [int(np.clip(c[a] - patch // 2, 0, shape[a] - patch)) for a in range(3)]
        mode = "fg"
    else:
        starts = [int(rng.integers(0, shape[a] - patch + 1)) for a in range(3)]
        mode = "rand"
    sl = tuple(slice(starts[a], starts[a] + patch) for a in range(3))
    img_c = img[:, sl[0], sl[1], sl[2]]
    seg_c = seg[sl]
    assert img_c.shape == (img.shape[0], patch, patch, patch), img_c.shape
    assert seg_c.shape == (patch, patch, patch), seg_c.shape
    return np.ascontiguousarray(img_c), np.ascontiguousarray(seg_c), mode


class BraTSPatchDataset(Dataset):
    """Caches a few normalised volumes in RAM and draws patches on demand."""

    def __init__(self, case_ids, patch, p_foreground, patches_per_epoch, seed):
        self.case_ids = case_ids
        self.patch = patch
        self.p_fg = p_foreground
        self.n = patches_per_epoch
        self.seed = seed
        self.cache, self.load_times = {}, {}
        for cid in case_ids:
            t0 = time.time()
            img, seg = load_case(DATA / cid)
            self.cache[cid] = (znorm(img).astype(np.float32), seg)
            self.load_times[cid] = time.time() - t0

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed * 100003 + idx)
        cid = self.case_ids[idx % len(self.case_ids)]
        img, seg = self.cache[cid]
        ic, sc, _ = sample_patch(img, seg, self.patch, rng, self.p_fg)
        return torch.from_numpy(ic).float(), torch.from_numpy(sc).long()


def fg_slice(seg3d):
    fg = [(seg3d[:, :, k] > 0).sum() for k in range(seg3d.shape[2])]
    return int(np.argmax(fg)) if max(fg) > 0 else seg3d.shape[2] // 2


def main():
    torch.manual_seed(config["seed"]); np.random.seed(config["seed"])
    dev = torch.device(config["device"]); p = config["patch"]

    case_ids = select_cases(config["n_cases"], config["et_min_vox"], config["seed"])
    config["case_ids"] = case_ids
    print("cases:", case_ids, "| device:", config["device"])

    ds = BraTSPatchDataset(case_ids, p, config["p_foreground"], config["patches_per_epoch"], config["seed"])
    loader = DataLoader(ds, batch_size=config["batch_size"], shuffle=True, num_workers=0)
    print("case load times (s):", {k: round(v, 2) for k, v in ds.load_times.items()})

    # ---- Part 2: sanity (stats + montage) ----
    rng = np.random.default_rng(config["seed"])
    stats, montage = [], []
    for j in range(config["sanity_draws"]):
        cid = case_ids[j % len(case_ids)]
        img, seg = ds.cache[cid]
        ic, sc, mode = sample_patch(img, seg, p, rng, config["p_foreground"])
        brain = (ic != 0).any(0)
        stats.append(dict(case=cid, mode=mode, shape=list(sc.shape),
                          brain_frac=round(float(brain.mean()), 3),
                          fg_frac=round(float((sc > 0).mean()), 4),
                          labels=sorted(set(np.unique(sc).tolist()))))
        montage.append((cid, mode, ic, sc))

    # throughput over one epoch (cached sampling; disk cost is the load_times above)
    t0 = time.time(); cnt = 0
    for xb, yb in loader:
        cnt += xb.shape[0]
    pps = cnt / (time.time() - t0)

    all_64 = all(s["shape"] == [p, p, p] for s in stats)
    fg_ok = all(s["fg_frac"] > 0 for s in stats if s["mode"] == "fg")
    sanity_ok = all_64 and fg_ok
    print("sanity:", "OK" if sanity_ok else "PROBLEM",
          f"| all {p}^3: {all_64} | fg patches have fg: {fg_ok} | ~{pps:.0f} patches/s (cached)")

    apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (cid, mode, ic, sc) in zip(axes.ravel(), montage):
        z = fg_slice(sc)
        ax.imshow(np.rot90(ic[1, :, :, z]), cmap="gray")  # t1c
        m = np.ma.masked_where(sc[:, :, z] == 0, sc[:, :, z])
        ax.imshow(np.rot90(m), cmap="jet", alpha=0.5, vmin=1, vmax=3)
        ax.set_title(f"{cid[-5:]} [{mode}] fg={ (sc>0).mean()*100:.1f}%", fontsize=9)
        ax.axis("off")
    fig.suptitle("Sampled patches (t1c + seg overlay): fg-centred contain tumour, random vary")
    save_fig(fig, "patches_montage", outdir=str(OUT), config=config)

    # ---- Part 3: overfit a frozen multi-case batch drawn through the sampler ----
    bx, by = [], []
    for i in range(config["batch_size"]):
        cid = case_ids[i % len(case_ids)]
        img, seg = ds.cache[cid]
        ic, sc, _ = sample_patch(img, seg, p, np.random.default_rng(1000 + i), p_foreground=1.0)
        bx.append(ic); by.append(sc)
    x = torch.from_numpy(np.stack(bx)).float().to(dev)
    y = torch.from_numpy(np.stack(by)).long().to(dev)
    print("frozen batch:", tuple(x.shape), "from cases", [case_ids[i % len(case_ids)] for i in range(config["batch_size"])])

    model = TinyUNet3D(4, 4, 16).to(dev)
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
            d = np.mean([region_dice(pred[b], y[b]) for b in range(pred.shape[0])], 0)
            hist["iter"].append(it); hist["loss"].append(loss.item())
            hist["WT"].append(d[0]); hist["TC"].append(d[1]); hist["ET"].append(d[2])
            print(f"  iter {it:4d}  loss {loss.item():.4f}  WT {d[0]:.3f}  TC {d[1]:.3f}  ET {d[2]:.3f}")

    wt, tc, et = hist["WT"][-1], hist["TC"][-1], hist["ET"][-1]
    overfit_ok = min(wt, tc, et) >= 0.97 and hist["loss"][-1] < 0.25 * hist["loss"][0]
    verdict = "PASS" if (sanity_ok and overfit_ok) else "FAIL"

    fig2, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(hist["iter"], hist["loss"], color="#000000")
    a1.set_xlabel("iteration"); a1.set_ylabel("Dice+CE loss"); a1.set_title("Frozen-batch loss")
    for r in ("WT", "TC", "ET"):
        a2.plot(hist["iter"], hist[r], label=r, color=REGION_COLORS[r])
    a2.axhline(0.97, ls="--", color="#888888", lw=1)
    a2.set_ylim(0, 1.02); a2.set_xlabel("iteration"); a2.set_ylabel("training Dice")
    a2.set_title("Per-region Dice (batch of 3 via sampler)"); a2.legend()
    fig2.suptitle(f"Overfit through sampler — {verdict}  (WT {wt:.2f} / TC {tc:.2f} / ET {et:.2f})")
    save_fig(fig2, "batch_overfit_curve", outdir=str(OUT), config=config)

    model.eval()
    with torch.no_grad():
        preds = model(x).argmax(1).cpu().numpy()
    yb = y.cpu().numpy(); xb = x.cpu().numpy()
    fig3, axes = plt.subplots(config["batch_size"], 2, figsize=(7, 3.2 * config["batch_size"]))
    for b in range(config["batch_size"]):
        z = fg_slice(yb[b])
        for ax, mask, name in ((axes[b, 0], yb[b], "GT"), (axes[b, 1], preds[b], "pred")):
            ax.imshow(np.rot90(xb[b, 1, :, :, z]), cmap="gray")
            ax.imshow(np.rot90(np.ma.masked_where(mask[:, :, z] == 0, mask[:, :, z])),
                      cmap="jet", alpha=0.5, vmin=1, vmax=3)
            ax.set_title(f"case {b} {name}"); ax.axis("off")
    fig3.suptitle("Frozen batch: GT vs prediction")
    save_fig(fig3, "pred_vs_gt_batch", outdir=str(OUT), config=config)

    # ---- records ----
    summary = {
        "verdict": verdict, "sanity_ok": sanity_ok, "overfit_ok": overfit_ok,
        "all_patches_64": all_64, "fg_patches_have_fg": fg_ok,
        "patches_per_sec_cached": round(pps, 1),
        "case_load_times_s": {k: round(v, 2) for k, v in ds.load_times.items()},
        "final_dice": {"WT": wt, "TC": tc, "ET": et}, "final_loss": hist["loss"][-1],
        "per_patch": stats, "config": config,
    }
    (OUT / "sampler_stats.json").write_text(json.dumps(summary, indent=2))
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    (OUT / "result.txt").write_text(
        f"{verdict}\nsanity_ok {sanity_ok} (all {p}^3 {all_64}, fg patches have fg {fg_ok})\n"
        f"overfit through sampler: WT {wt:.3f} TC {tc:.3f} ET {et:.3f}\n"
        f"throughput ~{pps:.0f} patches/s (cached)\ncases {case_ids}\n"
    )
    print(json.dumps(summary, indent=2))
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
