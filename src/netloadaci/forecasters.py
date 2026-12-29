"""Probabilistic base forecasters: quantile LightGBM, quantile regression forest, LSTM-quantile.
All output quantiles QS = (alpha/2, 0.5, 1 - alpha/2) for alpha = 0.1; crossing is removed by sorting."""
from __future__ import annotations

import numpy as np

from .features import FEATURES, sequence, tabular

QS = (0.05, 0.5, 0.95)


class QLGBM:
    name = "LGBM-Q"

    def __init__(self, seed: int, cfg: dict):
        self.seed, self.cfg = seed, cfg

    def fit(self, y, W, cal, days):
        import lightgbm as lgb
        X, t = tabular(y, W, cal, days), y[days].ravel()
        self.models = []
        for q in QS:
            p = dict(objective="quantile", alpha=q, learning_rate=self.cfg.get("lr", 0.05),
                     num_leaves=self.cfg.get("num_leaves", 31), min_data_in_leaf=20, feature_fraction=0.9,
                     bagging_fraction=0.8, bagging_freq=1, seed=self.seed, verbose=-1,
                     num_threads=self.cfg.get("threads", 4), deterministic=True)
            ds = lgb.Dataset(X, t, feature_name=FEATURES, categorical_feature=["slot", "dow"])
            self.models.append(lgb.train(p, ds, num_boost_round=self.cfg.get("rounds", 500)))
        return self

    def predict(self, y, W, cal, days):
        X = tabular(y, W, cal, days)
        P = np.stack([m.predict(X) for m in self.models], -1).reshape(len(days), 48, 3)
        return np.sort(P, -1)

    def save(self, path):
        for q, m in zip(QS, self.models):
            m.save_model(f"{path}_q{int(q * 100):02d}.txt")


class QRF:
    name = "QRF"

    def __init__(self, seed: int, cfg: dict):
        self.seed, self.cfg = seed, cfg

    def fit(self, y, W, cal, days):
        from quantile_forest import RandomForestQuantileRegressor
        X, t = tabular(y, W, cal, days), y[days].ravel()
        self.m = RandomForestQuantileRegressor(n_estimators=self.cfg.get("trees", 300),
                                               min_samples_leaf=self.cfg.get("min_leaf", 10), max_features=0.5,
                                               random_state=self.seed, n_jobs=self.cfg.get("threads", 4))
        self.m.fit(X, t)
        return self

    def predict(self, y, W, cal, days):
        P = self.m.predict(tabular(y, W, cal, days), quantiles=list(QS))
        return np.sort(np.asarray(P).reshape(len(days), 48, 3), -1)

    def save(self, path):  # forests are large and deterministic given seed/config: not archived
        pass


class LSTMQ:
    """Encoder LSTM over the previous 7 days (336 half-hours of net load, GHI, temperature);
    a shared per-slot head maps [h, slot/day features] to the three quantiles (pinball loss)."""
    name = "LSTM-Q"

    def __init__(self, seed: int, cfg: dict):
        self.seed, self.cfg = seed, cfg

    def _net(self, n_in_tgt):
        import torch.nn as nn
        H = self.cfg.get("hidden", 48)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(3, H, batch_first=True)
                self.head = nn.Sequential(nn.Linear(H + n_in_tgt, 64), nn.ReLU(), nn.Dropout(0.1),
                                          nn.Linear(64, 3))

            def forward(self, seq, tgt):
                _, (h, _) = self.lstm(seq)
                h = h[-1][:, None, :].expand(-1, tgt.shape[1], -1)
                return self.head(__import__("torch").cat([h, tgt], -1))
        return Net()

    def fit(self, y, W, cal, days):
        import torch
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.set_num_threads(self.cfg.get("threads", 4))
        yy = y[days]
        self.stats = {"y": (float(yy.mean()), float(yy.std() + 1e-6)),
                      "ghi": (float(W["ghi"][days].mean()), float(W["ghi"][days].std() + 1e-6)),
                      "temp": (float(W["temp"][days].mean()), float(W["temp"][days].std() + 1e-6))}
        seq, tgt = sequence(y, W, cal, days, self.stats)
        T = (yy - self.stats["y"][0]) / self.stats["y"][1]
        n = len(days)
        nval = max(1, int(0.15 * n))  # last 15% of training days (time-ordered) for early stopping
        tr, va = np.arange(n - nval), np.arange(n - nval, n)
        seq_t, tgt_t, T_t = map(torch.tensor, (seq, tgt, T.astype(np.float32)))
        self.net = self._net(tgt.shape[-1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.cfg.get("lr", 2e-3), weight_decay=1e-4)
        q = torch.tensor(QS)

        def loss_fn(pred, tgt_y):
            e = tgt_y[..., None] - pred
            return torch.maximum(q * e, (q - 1) * e).mean()

        best, best_state, bad = 1e9, None, 0
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.cfg.get("epochs", 150)):
            self.net.train()
            perm = tr[torch.randperm(len(tr), generator=g).numpy()]
            for b in range(0, len(perm), 32):
                i = perm[b:b + 32]
                opt.zero_grad()
                loss_fn(self.net(seq_t[i], tgt_t[i]), T_t[i]).backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = float(loss_fn(self.net(seq_t[va], tgt_t[va]), T_t[va]))
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.cfg.get("patience", 20):
                    break
        self.net.load_state_dict(best_state)
        self.epochs_run, self.best_val = ep + 1, best
        return self

    def predict(self, y, W, cal, days):
        import torch
        seq, tgt = sequence(y, W, cal, days, self.stats)
        self.net.eval()
        with torch.no_grad():
            P = self.net(torch.tensor(seq), torch.tensor(tgt)).numpy()
        P = P * self.stats["y"][1] + self.stats["y"][0]
        return np.sort(P, -1)

    def save(self, path):
        import torch
        torch.save({"state": self.net.state_dict(), "stats": self.stats, "cfg": self.cfg}, path + ".pt")


REGISTRY = {"lgbm": QLGBM, "qrf": QRF, "lstm": LSTMQ}
