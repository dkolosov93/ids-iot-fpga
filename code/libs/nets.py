"""Torch models (MLP, DNN, 1-D CNN, AE, and their 4-bit FINN versions) behind sklearn interfaces.

The float nets use only ops the DPUCZDX8G and the ZU NPU map to one subgraph: Linear, Conv2d, BN after
conv, ReLU. No BatchNorm1d after Linear there (it does not fold into FC and falls back to the ARM); the
FINN-only mlp_finn / dnn_finn do use it.
"""
from __future__ import annotations  # the Vitis AI 3.5 container (deploy_dpu.py) runs Python 3.8

import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def signed_log1p(X: np.ndarray) -> np.ndarray:
    """sign(x) log1p(|x|): the NN cells' input step before the scaler (heavy-tailed rates / sizes / counts)."""
    return np.sign(X) * np.log1p(np.abs(X))


def signed_expm1(X: np.ndarray) -> np.ndarray:
    return np.sign(X) * np.expm1(np.abs(X))


def _layers(cfg: dict, quant: bool) -> tuple:
    """(input quantizer, Linear(i, o, wbits), Conv2d(i, o, k, wbits), ReLU()) for the *_finn nets: Brevitas, or the
    float twin's plain layers at the same module indices, so the twin's state_dict loads into the quantized net."""
    if not quant:
        return (nn.Identity(), lambda i, o, wb: nn.Linear(i, o, bias=False),
                lambda i, o, k, wb: nn.Conv2d(i, o, (1, k), padding=(0, k // 2), bias=False), nn.ReLU)
    # brevitas lives only in .venv-finn (FINN pins its own torch)
    from brevitas.nn import QuantConv2d, QuantIdentity, QuantLinear, QuantReLU
    return (QuantIdentity(bit_width=cfg["input_bits"]),
            lambda i, o, wb: QuantLinear(i, o, bias=False, weight_bit_width=wb),
            lambda i, o, k, wb: QuantConv2d(i, o, (1, k), padding=(0, k // 2), bias=False, weight_bit_width=wb),
            lambda: QuantReLU(bit_width=cfg["act_bits"]))


class CNN1D(nn.Module):
    """1-D conv over the feature vector, written as Conv2d with (1, k) kernels: the DPU has no Conv1d.

    kind "cnn_finn" is the same net with Brevitas quantizers (input / weight / activation bit-widths
    from cfg; first conv and head at edge_weight_bits) and bias-free conv/linear, so BN + QuantReLU
    streamline into FINN thresholds. quant=False builds its float twin.
    """

    def __init__(self, cfg: dict, d_in: int, n_out: int, quant: bool = True):
        super().__init__()
        k, c, layers = cfg["kernel"], 1, []
        if cfg["kind"] == "cnn_finn":
            inp, lin, conv, relu = _layers(cfg, quant)
            layers.append(inp)
            for i, co in enumerate(cfg["channels"]):
                layers += [conv(c, co, k, cfg["edge_weight_bits"] if i == 0 else cfg["weight_bits"]),
                           nn.BatchNorm2d(co), relu()]
                c = co
            self.head = lin(c * d_in, n_out, cfg["edge_weight_bits"])
        else:
            for co in cfg["channels"]:
                layers += [nn.Conv2d(c, co, (1, k), padding=(0, k // 2)), nn.BatchNorm2d(co), nn.ReLU()]
                c = co
            self.head = nn.Linear(c * d_in, n_out)
        self.features = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:  # export feeds (N, 1, 1, d) directly, so no Reshape lands at the head of FINN's graph
            x = x.view(x.size(0), 1, 1, -1)
        return self.head(self.features(x).flatten(1))


def build_net(cfg: dict, d_in: int, n_out: int, quant: bool = True) -> nn.Module:
    """quant=False: the float twin of a *_finn net (ignored by the float kinds)."""
    if cfg["kind"] in ("cnn", "cnn_finn"):
        return CNN1D(cfg, d_in, n_out, quant)
    layers, d = [], d_in
    if cfg["kind"] in ("mlp_finn", "dnn_finn"):
        # FINN-only, so BatchNorm1d is fine here: it streamlines into the QuantReLU thresholds (FINN's TFC pattern)
        inp, lin, _, relu = _layers(cfg, quant)
        layers.append(inp)
        for i, h in enumerate(cfg["hidden"]):
            layers += [lin(d, h, cfg["edge_weight_bits"] if i == 0 else cfg["weight_bits"]), nn.BatchNorm1d(h),
                       relu(), nn.Dropout(cfg["dropout"])]
            d = h
        # one hidden layer (MLP): keep the head at weight_bits so the net still has 4-bit weights (user 2026-11-03)
        head_bits = cfg["edge_weight_bits"] if len(cfg["hidden"]) > 1 else cfg["weight_bits"]
        return nn.Sequential(*layers, lin(d, n_out, head_bits))
    for h in cfg["hidden"]:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(cfg["dropout"])]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, n_out))


def load_float(path) -> nn.Module:
    """net.pt written by export_board.py -> eval-mode float net (also imported inside the Vitis AI containers)."""
    ck = torch.load(path, map_location="cpu")
    net = build_net(ck["cfg"], ck["d_in"], ck["n_out"])
    net.load_state_dict(ck["state_dict"])
    return net.eval()


def train(net: nn.Module, X: np.ndarray, T: np.ndarray, loss_fn: nn.Module, cfg: dict) -> nn.Module:
    """Fixed-epoch minibatch Adam, data on device (the AE feature selector); returns the net on CPU."""
    net.to(DEVICE).train()
    X_t, T_t = torch.as_tensor(X, device=DEVICE), torch.as_tensor(T, device=DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    for _ in range(cfg["epochs"]):
        for idx in torch.randperm(len(X_t), device=DEVICE).split(cfg["batch_size"]):
            opt.zero_grad()
            loss_fn(net(X_t[idx]), T_t[idx]).backward()
            opt.step()
    return net.cpu().eval()


def train_es(net: nn.Module, X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray,
             cfg: dict, weight: np.ndarray | None = None) -> tuple[nn.Module, int]:
    """Classifier recipe: AdamW, cosine LR to 0 over cfg epochs, early stop on the val rows' cross-entropy
    (patience), best weights restored. weight: per-class training-loss weights (the val loss stays unweighted).
    Returns (net on CPU so pipelines pickle portably, best epoch, 1-based)."""
    net.to(DEVICE)
    w_t = None if weight is None else torch.as_tensor(weight, dtype=torch.float32, device=DEVICE)
    X_t, y_t = torch.as_tensor(X, device=DEVICE), torch.as_tensor(y, device=DEVICE)
    tr_t, va_t = torch.as_tensor(tr, device=DEVICE), torch.as_tensor(va, device=DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    # BatchNorm1d cannot train on a 1-row batch
    bn1d = any(isinstance(m, nn.BatchNorm1d) for m in net.modules())
    best, best_loss, best_ep, wait = None, float("inf"), 0, 0  # a NaN loss never improves: best stays None, fails loudly
    for ep in range(1, cfg["epochs"] + 1):
        net.train()
        for idx in tr_t[torch.randperm(len(tr_t), device=DEVICE)].split(cfg["batch_size"]):
            if bn1d and len(idx) < 2:
                continue
            opt.zero_grad()
            F.cross_entropy(net(X_t[idx]), y_t[idx], weight=w_t).backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            loss = sum(F.cross_entropy(net(X_t[i]), y_t[i], reduction="sum").item() for i in va_t.split(8192)) / len(va)
        if loss < best_loss:
            # whole-module copy, not a state_dict: Brevitas runtime-stat scales change their state keys mid-training
            best, best_loss, best_ep, wait = copy.deepcopy(net), loss, ep, 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    return best.cpu().eval(), best_ep


@torch.no_grad()
def infer(net: nn.Module, X: np.ndarray) -> np.ndarray:
    return net(torch.as_tensor(np.asarray(X, np.float32))).numpy()


class TorchClassifier(ClassifierMixin, BaseEstimator):
    """cfg["class_weight"] true: 'balanced' class weights on the training loss (imbalance ablation)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchClassifier":
        c = self.cfg
        self.classes_, yi = np.unique(y, return_inverse=True)
        X = np.asarray(X, np.float32)
        d, K = X.shape[1], len(self.classes_)
        val = getattr(self, "val_rows", None)
        if val is None:  # standalone use: validation split from the rows given
            tr, va = train_test_split(np.arange(len(yi)), test_size=c["val_frac"], stratify=yi, random_state=c["seed"])
        else:  # inside ValPipeline: real training-fold rows held out before resampling, already transformed
            Xv, yv = val()
            tr, va = np.arange(len(yi)), np.arange(len(yi), len(yi) + len(yv))
            X, yi = np.vstack([X, np.asarray(Xv, np.float32)]), np.concatenate([yi, np.searchsorted(self.classes_, yv)])
        w = len(tr) / (K * np.bincount(yi[tr], minlength=K)) if c.get("class_weight") else None
        net, ep = train_es(build_net(c, d, K, quant=False), X, yi, tr, va, c, weight=w)
        self.best_epoch_ = {"best_epoch": ep}  # logged per fold by run_cv
        if c["kind"].endswith("_finn"):  # QAT starts from the trained float twin
            self.float_twin_ = net  # run_cv scores it on the test fold: quantisation cost = W4A4 vs this twin
            q = build_net(c, d, K)
            assert not q.load_state_dict(net.state_dict(), strict=False).unexpected_keys
            net, ep_q = train_es(q, X, yi, tr, va, c, weight=w)
            self.best_epoch_ = {"best_epoch_float": ep, "best_epoch": ep_q}
        self.net_ = net
        return self

    def twin_proba(self, X: np.ndarray) -> np.ndarray:
        return torch.softmax(torch.from_numpy(infer(self.float_twin_, X)), 1).numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return torch.softmax(torch.from_numpy(infer(self.net_, X)), 1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]
