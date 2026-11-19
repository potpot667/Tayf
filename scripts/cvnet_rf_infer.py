"""Score exported Tayf windows with the pretrained CVNet-RF models (sohelimi/cvnet-rf, RadioML 2018.01A, 24 classes).

Runs in a separate PyTorch environment (C:/Users/USER/.venvs/tayf-dl), NOT the tayf env:
    <venv>/python scripts/cvnet_rf_infer.py <windows.npz> <weights dir> <out.npz>

The two architectures below are re-written from the demo Space's app.py (sohelimi/cvnet-rf-demo): the
model card's inference.py does NOT match the published checkpoints (different layers). Same layer
names as the checkpoints, so the published state dicts load with strict=True. The checkpoints are loaded with torch.load(weights_only=True): plain
tensors only, no pickled code is executed (their own loader uses weights_only=False).

Input contract of the published models: (2, 1024) float32, rows I and Q, each row z-scored
(zero mean, unit std). A Tayf window is 4096 complex samples -> 4 consecutive 1024-sample chunks,
each z-scored as above; a window's probabilities = the mean of its 4 chunks' softmax.
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ["OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK", "16APSK", "32APSK", "64APSK", "128APSK",
           "16QAM", "32QAM", "64QAM", "128QAM", "256QAM", "AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC", "FM",
           "GMSK", "OQPSK"]


class ComplexConv1d(nn.Module):
    def __init__(self, i, o, k, padding=0):
        super().__init__()
        self.weight_r, self.weight_i = nn.Parameter(torch.zeros(o, i, k)), nn.Parameter(torch.zeros(o, i, k))
        self.bias_r, self.bias_i = nn.Parameter(torch.zeros(o)), nn.Parameter(torch.zeros(o))
        self.padding = padding

    def forward(self, r, q):
        c = lambda x, w: F.conv1d(x, w, None, padding=self.padding)
        return (c(r, self.weight_r) - c(q, self.weight_i) + self.bias_r.view(1, -1, 1),
                c(r, self.weight_i) + c(q, self.weight_r) + self.bias_i.view(1, -1, 1))


class ComplexBatchNorm1d(nn.Module):
    """Complex whitening BN (inference: running statistics)."""
    def __init__(self, n, eps=1e-5):
        super().__init__()
        self.eps = eps
        for k in ("gamma_rr", "gamma_ii", "gamma_ri", "beta_r", "beta_i"):
            setattr(self, k, nn.Parameter(torch.zeros(n)))
        for k in ("running_mean_r", "running_mean_i", "running_Vrr", "running_Vii", "running_Vri"):
            self.register_buffer(k, torch.zeros(n))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, r, q):
        v = lambda t: t.view(1, -1, 1)
        rc, qc = r - v(self.running_mean_r), q - v(self.running_mean_i)
        Vrr, Vii, Vri = self.running_Vrr, self.running_Vii, self.running_Vri
        s = torch.sqrt((Vrr * Vii - Vri * Vri).clamp(min=self.eps))
        t = torch.sqrt(Vrr + Vii + 2 * s + self.eps)
        ist = 1 / (s * t + self.eps)
        Wrr, Wri, Wii = v((Vii + s) * ist), v(-Vri * ist), v((Vrr + s) * ist)
        yr, yi = Wrr * rc + Wri * qc, Wri * rc + Wii * qc
        grr, gri, gii = v(self.gamma_rr), v(self.gamma_ri), v(self.gamma_ii)
        return grr * yr + gri * yi + v(self.beta_r), gri * yr + gii * yi + v(self.beta_i)


class ModReLU(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(n))

    def forward(self, r, q):
        mag = torch.sqrt(r ** 2 + q ** 2 + 1e-8)
        g = torch.relu(mag + self.bias.view(1, -1, 1)) / mag
        return g * r, g * q


def complex_maxpool(r, q, k=2):
    """Keep the complex sample with the largest magnitude in each pair."""
    _, idx = F.max_pool1d(torch.sqrt(r ** 2 + q ** 2 + 1e-8), k, k, return_indices=True)
    return r.gather(2, idx), q.gather(2, idx)


class ComplexBlock(nn.Module):
    def __init__(self, i, o, k=7):
        super().__init__()
        self.conv, self.bn, self.act = ComplexConv1d(i, o, k, k // 2), ComplexBatchNorm1d(o), ModReLU(o)

    def forward(self, r, q):
        return complex_maxpool(*self.act(*self.bn(*self.conv(r, q))))


class ComplexCNN(nn.Module):
    def __init__(self, n_cls=24):
        super().__init__()
        self.block1, self.block2 = ComplexBlock(1, 32), ComplexBlock(32, 64)
        self.block3, self.block4 = ComplexBlock(64, 128), ComplexBlock(128, 128)
        self.fc = nn.Linear(128, n_cls)

    def forward(self, x):
        r, q = x[:, 0:1].contiguous(), x[:, 1:2].contiguous()
        for b in (self.block1, self.block2, self.block3, self.block4):
            r, q = b(r, q)
        return self.fc(torch.sqrt(r ** 2 + q ** 2 + 1e-8).mean(2))


class ResBlock1d(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv1d(i, o, 3, stride=stride, padding=1, bias=False), nn.BatchNorm1d(o)
        self.conv2, self.bn2 = nn.Conv1d(o, o, 3, padding=1, bias=False), nn.BatchNorm1d(o)
        self.shortcut = (nn.Sequential(nn.Conv1d(i, o, 1, stride=stride, bias=False), nn.BatchNorm1d(o))
                         if stride != 1 or i != o else nn.Identity())

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))) + self.shortcut(x))


class RealCNN(nn.Module):
    def __init__(self, n_cls=24):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(2, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(64), nn.ReLU())
        self.block1, self.block2 = ResBlock1d(64, 64), ResBlock1d(64, 128, 2)
        self.block3, self.block4 = ResBlock1d(128, 256, 2), ResBlock1d(256, 256, 2)
        self.fc1, self.fc2 = nn.Linear(256, 128), nn.Linear(128, n_cls)

    def forward(self, x):
        x = self.block4(self.block3(self.block2(self.block1(self.stem(x)))))
        return self.fc2(F.relu(self.fc1(x.mean(2))))


def load(kind: str, path: str) -> nn.Module:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    m = ComplexCNN() if kind == "complex" else RealCNN()
    m.load_state_dict(ckpt["model_state"] if "model_state" in ckpt else ckpt)
    return m.eval()


def chunks(windows: np.ndarray) -> np.ndarray:
    """(k, 4096) complex -> (4k, 2, 1024) float32, each chunk's I and Q rows z-scored."""
    c = windows.reshape(len(windows) * 4, 1024)
    x = np.stack([c.real, c.imag], 1).astype(np.float32)
    return (x - x.mean(2, keepdims=True)) / (x.std(2, keepdims=True) + 1e-8)


@torch.no_grad()
def score(model, windows: np.ndarray, batch: int = 256) -> tuple[np.ndarray, float]:
    x = chunks(windows)
    t0 = time.perf_counter()
    p = np.concatenate([F.softmax(model(torch.from_numpy(x[i:i + batch])), 1).numpy() for i in range(0, len(x), batch)])
    dt = time.perf_counter() - t0
    return p.reshape(len(windows), 4, -1).mean(1), dt / max(len(windows), 1)


def main(inp: str, wdir: str, out: str) -> None:
    torch.set_num_threads(4)
    d = np.load(inp)
    res = {"classes": np.array(CLASSES)}
    for kind, f in (("complex", "complex_best.pt"), ("real", "real_best.pt")):
        m = load(kind, f"{wdir}/{f}")
        for key in [k for k in d.files if k.startswith("win_")]:
            p, s = score(m, d[key])
            res[f"{kind}_{key[4:]}"] = p.astype(np.float32)
            res[f"{kind}_{key[4:]}_s_per_window"] = np.array(s)
        # single-window latency (one 4096 window = 4 chunks), median of 30
        w1 = d[[k for k in d.files if k.startswith("win_")][0]][:1]
        t = [score(m, w1)[1] for _ in range(30)]
        res[f"{kind}_latency_ms_one_window"] = np.array(np.median(t) * 1e3)
        res[f"{kind}_params"] = np.array(sum(p.numel() for p in m.parameters()))
    np.savez(out, **res)
    print("saved", out, {k: res[k].shape for k in res if not k.endswith("s_per_window")})


if __name__ == "__main__":
    main(*sys.argv[1:4])
