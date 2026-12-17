import warnings
import numpy as np
import torch
from torch import nn


def ae_scores(X, hidden=64, bottleneck=8, epochs=50, lr=1e-3, batch=64, seed=0, device="cpu"):
    # device: "cpu" (default) or "cuda". If "cuda" is asked for but no GPU is
    # available, it warns and falls back to the CPU. GPU results match the CPU
    # closely but not bit for bit (different floating-point kernels).
    if device == "cuda" and not torch.cuda.is_available():
        warnings.warn("CUDA requested but not available; using CPU")
        device = "cpu"
    torch.manual_seed(seed)
    Xs = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    T = torch.tensor(Xs, dtype=torch.float32, device=device)
    d = T.shape[1]

    model = nn.Sequential(
        nn.Linear(d, hidden), nn.ReLU(),
        nn.Linear(hidden, bottleneck), nn.ReLU(),
        nn.Linear(bottleneck, hidden), nn.ReLU(),
        nn.Linear(hidden, d),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    g = torch.Generator().manual_seed(seed)   # CPU generator: same batch order on any device

    for _ in range(epochs):
        for idx in torch.randperm(len(T), generator=g).to(device).split(batch):
            opt.zero_grad()
            loss = loss_fn(model(T[idx]), T[idx])
            loss.backward()
            opt.step()

    with torch.no_grad():
        err = ((model(T) - T) ** 2).mean(dim=1)
    return err.cpu().numpy()