"""CNN, CNN + LSTM and hybrid of notebook 14. Run with the tayf-dl Python (PyTorch, no pandas); reads and writes npz only.

    python scripts/exp14/1_networks.py cnn 0 [rounds] [threads]      # finished ones are skipped"""
import json, os, sys, time
import numpy as np
import torch
from torch import nn
D = "data/ml/exp14"
CLASSES, BATCH, LR = 12, 128, 2e-3


C = lambda a, b, k, s, p: nn.Conv2d(a, b, (1, k), (1, s), (0, p), bias=False)      # 1-D convolutions in the layout that is fastest on a CPU


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__(); self.f = nn.Sequential(C(a, b, 7, 2, 3), nn.BatchNorm2d(b), nn.ReLU(), C(b, b, 7, 1, 3), nn.BatchNorm2d(b)); self.s = nn.Sequential(C(a, b, 1, 2, 0), nn.BatchNorm2d(b))
    def forward(self, x): return torch.relu(self.f(x) + self.s(x))


class Net(nn.Module):
    """4096 I/Q samples -> 1024 x 32 -> 128 x 128 -> mean and spread over time -> class. lstm: reads the 256 steps in order; hybrid: 25 features join at the end."""
    def __init__(self, kind):
        super().__init__(); self.kind = kind; self.stem = nn.Sequential(C(2, 32, 15, 4, 7), nn.BatchNorm2d(32), nn.ReLU()); self.a, self.b, self.c = Block(32, 64), Block(64, 96), Block(96, 128)
        if kind == "lstm": self.r = nn.LSTM(96, 64, batch_first=True, bidirectional=True)
        if kind == "hybrid": self.h = nn.Sequential(nn.Linear(25, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.out = nn.Sequential(nn.Dropout(.3), nn.Linear(256 + (64 if kind == "hybrid" else 0), 96), nn.ReLU(), nn.Dropout(.3), nn.Linear(96, CLASSES))
    def forward(self, x, f):
        z = self.b(self.a(self.stem(x[:, :, None].contiguous(memory_format=torch.channels_last)))); z = self.r(z[:, :, 0].transpose(1, 2))[0].transpose(1, 2) if self.kind == "lstm" else self.c(z)[:, :, 0]; z = torch.cat([z.mean(2), z.std(2)], 1)
        return self.out(torch.cat([z, self.h(f)], 1) if self.kind == "hybrid" else z)


def unit(x): return x / torch.sqrt((x ** 2).sum(1, keepdim=True).mean(2, keepdim=True) + 1e-12)


def vary(x, noise, g):
    """Phase, time shift, small frequency shift, mirrored spectrum, added noise (never for the hybrid: its features would no longer fit)."""
    n, L = len(x), x.shape[2]; s = int(torch.randint(0, L, (1,), generator=g)); x = torch.roll(x, s, 2); t = torch.arange(L) / L
    a = 2 * np.pi * (torch.rand(n, 1, generator=g) + (torch.rand(n, 1, generator=g) - .5) * .02 * L * t); c, q = torch.cos(a), torch.sin(a); i, k = x[:, 0], x[:, 1] * (1 - 2. * (torch.rand(n, 1, generator=g) < .5)); x = torch.stack([i * c - k * q, i * q + k * c], 1)
    if noise: x = x + torch.randn(x.shape, generator=g) * (.7 * torch.rand(n, 1, 1, generator=g) ** 2) * (torch.rand(n, 1, 1, generator=g) < .5) / 2 ** .5
    return unit(x)


def load(p, idx=None):
    a = np.load(p, mmap_mode="r"); a = a if idx is None else a[idx]; return torch.from_numpy(np.ascontiguousarray(np.asarray(a, np.float32).transpose(0, 2, 1)))


def scores(net, path, F, n=512):
    a, net = np.load(path, mmap_mode="r"), net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(a), n): out.append(torch.softmax(net(unit(torch.from_numpy(np.ascontiguousarray(np.asarray(a[i:i + n], np.float32).transpose(0, 2, 1)))), torch.from_numpy(F[i:i + n])), 1).numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    kind, seed = sys.argv[1], int(sys.argv[2]); rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 30; torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 4); name = f"{D}/nets/{kind}_{seed}"; os.makedirs(f"{D}/nets", exist_ok=True)
    if os.path.exists(name + ".npz") and rounds > 1: sys.exit()
    z = np.load(f"{D}/labels.npz"); X = np.load(f"{D}/windows/train_all.npy", mmap_mode="r"); X = np.asarray(X); y, w, F = torch.from_numpy(z["y"]).long(), torch.from_numpy(z["w"]).float(), torch.from_numpy(z["F"]); vi, vy = z["val"], z["val_y"]; V, VF = unit(load(f"{D}/windows/captures.npy", vi)), torch.from_numpy(z["F_captures"][vi])
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); net = Net(kind).to(memory_format=torch.channels_last); first, count = np.unique(z["gid"], return_index=True, return_counts=True)[1:]; N = len(first); steps = N // BATCH;      # a round = one random window of every transmission
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3); plan = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=rounds * steps, pct_start=.2); best, H, t0 = -1, [], time.time()
    for e in range(rounds):
        net.train(); o = torch.from_numpy(first + (torch.rand(N, generator=g).numpy() * count).astype(int))[torch.randperm(N, generator=g)]; tot = 0.
        for b in range(steps):
            i = torch.sort(o[b * BATCH:(b + 1) * BATCH])[0]; x = vary(torch.from_numpy(X[i.numpy()].astype(np.float32)).permute(0, 2, 1), kind != "hybrid", g); L = (nn.functional.cross_entropy(net(x, F[i]), y[i], reduction="none", label_smoothing=.03) * w[i]).mean(); opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.); opt.step(); plan.step(); tot += float(L.detach())
            if rounds == 1 and b == 30: print(f"{31 * BATCH / (time.time() - t0):.0f} windows/s, {sum(p.numel() for p in net.parameters())} numbers"); sys.exit()
        net.eval()
        with torch.no_grad(): p = torch.cat([net(V[i:i + 512], VF[i:i + 512]).argmax(1) for i in range(0, len(V), 512)]).numpy()
        acc = float(np.mean([np.mean(p[vy == c] == c) for c in range(CLASSES)])); H.append([e, tot / steps, acc]); print(kind, seed, e, f"loss {tot / steps:.3f} val {100 * acc:.1f} % {time.time() - t0:.0f} s", flush=True)
        if acc > best: best = acc; torch.save(net.state_dict(), name + ".pt")
    net.load_state_dict(torch.load(name + ".pt", weights_only=True)); np.savez(name + ".npz", **{s: scores(net, f"{D}/windows/{s}.npy", z[f"F_{s}"]) for s in ("real", "outside", "captures")}); json.dump(dict(best=best, history=H, seconds=time.time() - t0), open(name + ".json", "w"))
