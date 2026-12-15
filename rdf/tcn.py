"""Global Temporal Convolutional Network for direct 16-step forecasting (CPU-sized).

Inputs per (series, origin o):
  past   [C_p, 56]: log1p(y), log1p(promo), sin/cos day-of-week, closed flag  for days o-55..o
  future [C_f, 16]: log1p(promo), holiday national/local, closed flag, sin/cos dow for o+1..o+16
  static: family id, store id (learned embeddings)
Output: 16 values of log1p(y_{o+1..o+16}); loss = MSE in log1p space (same target space as XGBoost).

Architecture: 4 residual blocks of dilated CAUSAL Conv1d (kernel 3, dilations 1,2,4,8; receptive
field 31 days) with 32 channels -> last time step -> concat(embeddings, flattened future covariates)
-> MLP(128) -> 16 outputs. Every past input index is <= o, enforced in `make_windows`.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

PAST, H = 56, 16


def calendar_channels(dates):
    dow = dates.dayofweek.to_numpy()
    return np.stack([np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)]).astype(np.float32)


def make_windows(m: dict, origin_idx: np.ndarray, with_target: bool = True):
    """Return tensors for all series x origins. origin_idx: integer positions in m['dates']."""
    Y = np.log1p(m["Y"])
    Pm = np.log1p(m["promo"])
    cal = calendar_channels(m["dates"])
    closed = m["known"]["closed_day"]
    hn, hl = m["known"]["hol_national"], m["known"]["hol_local"]
    S, T = Y.shape
    past, fut, tgt, sid = [], [], [], []
    for o in origin_idx:
        if o - PAST + 1 < 0 or (with_target and o + H >= T):
            raise ValueError(f"origin {o} outside the usable range")
        sl = slice(o - PAST + 1, o + 1)  # ends at o: no future values
        fl = slice(o + 1, o + H + 1)
        p = np.stack([Y[:, sl], Pm[:, sl], np.broadcast_to(cal[0, sl], (S, PAST)),
                      np.broadcast_to(cal[1, sl], (S, PAST)), closed[:, sl]], axis=1)
        f = np.stack([Pm[:, fl], hn[:, fl], hl[:, fl], closed[:, fl],
                      np.broadcast_to(cal[0, fl], (S, H)), np.broadcast_to(cal[1, fl], (S, H))], axis=1)
        past.append(p)
        fut.append(f)
        sid.append(np.arange(S))
        if with_target:
            tgt.append(Y[:, fl])
    out = {"past": torch.tensor(np.concatenate(past), dtype=torch.float32),
           "future": torch.tensor(np.concatenate(fut), dtype=torch.float32),
           "row": torch.tensor(np.concatenate(sid), dtype=torch.long)}
    if with_target:
        out["y"] = torch.tensor(np.concatenate(tgt), dtype=torch.float32)
    return out


class CausalBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, k: int = 3):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.act = nn.ReLU()

    def forward(self, x):
        y = nn.functional.pad(x, (self.pad, 0))  # left padding only: causal
        return x + self.act(self.conv(y))


class TCN(nn.Module):
    def __init__(self, n_family: int, n_store: int, c_past: int = 5, c_fut: int = 6, ch: int = 32):
        super().__init__()
        self.inp = nn.Conv1d(c_past, ch, 1)
        self.blocks = nn.Sequential(*[CausalBlock(ch, d) for d in (1, 2, 4, 8)])
        self.fam = nn.Embedding(n_family, 8)
        self.store = nn.Embedding(n_store, 8)
        self.head = nn.Sequential(nn.Linear(ch + 16 + c_fut * H, 128), nn.ReLU(), nn.Linear(128, H))

    def forward(self, past, future, fam, store):
        h = self.blocks(self.inp(past))[:, :, -1]
        z = torch.cat([h, self.fam(fam), self.store(store), future.flatten(1)], dim=1)
        return self.head(z)


def train_tcn(train: dict, fam_of_row, store_of_row, epochs: int = 8, seed: int = 0, val: dict | None = None,
              lr: float = 1e-3, batch: int = 512, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    model = TCN(int(fam_of_row.max()) + 1, int(store_of_row.max()) + 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    fam_t, store_t = torch.tensor(fam_of_row), torch.tensor(store_of_row)
    n = len(train["y"])
    best, best_state, hist = np.inf, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            b = perm[i : i + batch]
            r = train["row"][b]
            loss = nn.functional.mse_loss(model(train["past"][b], train["future"][b], fam_t[r], store_t[r]), train["y"][b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        vl = np.nan
        if val is not None:
            vl = float(nn.functional.mse_loss(predict_log(model, val, fam_t, store_t), val["y"]))
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
        hist.append({"epoch": ep + 1, "train_mse": tot / n, "inner_val_mse": vl})
        log(hist[-1])
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict_log(model, data, fam_t, store_t, batch: int = 4096):
    model.eval()
    out = []
    for i in range(0, len(data["row"]), batch):
        r = data["row"][i : i + batch]
        out.append(model(data["past"][i : i + batch], data["future"][i : i + batch], fam_t[r], store_t[r]))
    return torch.cat(out)
