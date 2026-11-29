"""Train the image encoder on annotated training images, then embed every split.

    python scripts/03_image_encoder.py [--quick]

Annotation = number of C-variant objects per image, available for the first
48 campaigns of the training order only. Writes {split}_imgemb.npz with a
17-d vector per image: 16-d embedding + predicted C count.

Training images are augmented with generic microscopy nuisances: flips and
90-degree rotations, extra Gaussian blur, brightness gain and pixel noise.
Model selection uses clean validation images only. --no_augment reproduces
the original encoder.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mycomech.data.dataset import IMAGE_ANNOTATION_CAMPAIGNS, training_order  # noqa: E402
from mycomech.models.encoders import ImageCNN  # noqa: E402
from mycomech.paths import SIM  # noqa: E402
from mycomech.sim.design import SPLITS  # noqa: E402

BLUR_MAX, GAIN, NOISE_MAX = 1.2, (0.75, 1.25), 0.04


def gaussian_blur(x, sigma):
    """x: (B, 1, H, W) float; sigma: (B,) per-image std (0 = no blur)."""
    r = 4
    k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    w = torch.exp(-0.5 * (k[None] / sigma.clamp(min=1e-3)[:, None]) ** 2)
    w = torch.where(sigma[:, None] > 1e-3, w, (k[None] == 0).to(x.dtype))
    w = (w / w.sum(1, keepdim=True))[:, None, None, :]              # (B, 1, 1, 2r+1)
    B = x.shape[0]
    y = torch.nn.functional.conv2d(x.transpose(0, 1), w, padding=(0, r), groups=B)
    y = torch.nn.functional.conv2d(y, w.transpose(2, 3), padding=(r, 0), groups=B)
    return y.transpose(0, 1)


def augment(x):
    """x: (B, 64, 64) uint8 -> augmented float images on the same 0-255 scale."""
    B = x.shape[0]
    x = x.float()[:, None] / 255.0
    k = int(torch.randint(4, (1,)))
    x = torch.rot90(x, k, dims=(2, 3))
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    blur = torch.rand(B, device=x.device) * BLUR_MAX * (torch.rand(B, device=x.device) < 0.5)
    x = gaussian_blur(x, blur)
    gain = torch.empty(B, 1, 1, 1, device=x.device).uniform_(*GAIN)
    x = 0.1 + (x - 0.1) * gain
    x = x + torch.randn_like(x) * torch.rand(B, 1, 1, 1, device=x.device) * NOISE_MAX
    return (x.clamp(0, 1) * 255)[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--no_augment", action="store_true")
    args = ap.parse_args()
    sim_dir = SIM / ("quick" if args.quick else "full")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    tr = np.load(sim_dir / "train.npz")
    n_ann = min(IMAGE_ANNOTATION_CAMPAIGNS, len(tr["sim_Q"]))
    idx = training_order(len(tr["sim_Q"]))[:n_ann]
    x = torch.from_numpy(tr["images"][idx].reshape(-1, 64, 64))
    y = torch.from_numpy(tr["image_nc"][idx].reshape(-1)).float()
    va = np.load(sim_dir / "val.npz")
    xv = torch.from_numpy(va["images"].reshape(-1, 64, 64))
    yv = torch.from_numpy(va["image_nc"].reshape(-1)).float()

    net = ImageCNN().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = torch.nn.PoissonNLLLoss(log_input=True)
    t0, best, best_state = time.time(), np.inf, None
    for ep in range(args.epochs if not args.quick else 2):
        net.train()
        perm = torch.randperm(len(x))
        for b in perm.split(256):
            xb = x[b].to(dev)
            _, logc = net(xb if args.no_augment else augment(xb))
            loss = loss_fn(logc, y[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(xv[b].to(dev))[1].exp().cpu() for b in torch.arange(len(xv)).split(1024)])
        mae = (pv - yv).abs().mean().item()
        r = np.corrcoef(pv.numpy(), yv.numpy())[0, 1]
        print(f"epoch {ep}: val count MAE {mae:.2f}, r {r:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if mae < best:
            best, best_state = mae, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    print(f"kept epoch with val count MAE {best:.2f}")

    torch.save(net.state_dict(), sim_dir / "image_cnn.pt")
    for name in SPLITS:
        d = np.load(sim_dir / f"{name}.npz")
        imgs = torch.from_numpy(d["images"].reshape(-1, 64, 64))
        outs = []
        with torch.no_grad():
            for b in torch.arange(len(imgs)).split(1024):
                e, logc = net(imgs[b].to(dev))
                outs.append(torch.cat([e, logc.exp().unsqueeze(-1)], -1).cpu())
        emb = torch.cat(outs).numpy().reshape(*d["images"].shape[:2], -1)
        np.savez(sim_dir / f"{name}_imgemb.npz", emb=emb)
    print(f"embeddings written to {sim_dir}")


if __name__ == "__main__":
    main()
