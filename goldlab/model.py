"""Meta-labeler : trois regimes d'apprentissage.

  batch      : un seul entrainement (reference, sert de temoin)
  refit      : reentrainement LightGBM sur fenetre glissante tous les N trades
  online     : apprentissage incremental reel (SGD log-loss, partial_fit)

CONTRAINTE CLE, valable pour les trois : au moment ou l'on decide de prendre
le trade ouvert en t, on ne peut avoir appris QUE des trades deja CLOTURES,
c'est-a-dire ceux dont t1 <= t. Un trade dure ici jusqu'a 48h ; ignorer ce
delai est la fuite de donnees la plus courante et la plus couteuse du trading
algorithmique. La boucle ci-dessous le respecte explicitement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:                                  # pragma: no cover
    HAS_LGB = False


LGB_PARAMS = dict(
    objective="binary", n_estimators=220, learning_rate=0.03,
    num_leaves=15, max_depth=4, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
    reg_lambda=5.0, verbose=-1, n_jobs=2,
)


class RunningScaler:
    """Standardisation incrementale (Welford) — pas de fuite du futur."""

    def __init__(self, d: int):
        self.n, self.mean, self.m2 = 0, np.zeros(d), np.zeros(d)

    def update(self, x: np.ndarray) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.n < 2:
            return np.zeros_like(x)
        std = np.sqrt(self.m2 / (self.n - 1))
        return np.clip((x - self.mean) / np.where(std > 1e-9, std, 1.0), -8, 8)


def _fit_lgb(X, y, w=None):
    if not HAS_LGB:
        m = SGDClassifier(loss="log_loss", alpha=1e-3, max_iter=2000, tol=1e-4)
        sc = StandardScaler().fit(X)
        m.fit(sc.transform(X), y, sample_weight=w)
        return ("sgd", sc, m)
    m = lgb.LGBMClassifier(**LGB_PARAMS)
    m.fit(X, y, sample_weight=w)
    return ("lgb", None, m)


def _predict(model, X):
    kind, sc, m = model
    Z = sc.transform(X) if sc is not None else X
    return m.predict_proba(Z)[:, 1]


def run_sequential(events: pd.DataFrame, X: pd.DataFrame, mode: str = "refit",
                   warmup: int = 300, refit_every: int = 25,
                   window: int | None = 1500,
                   weight_by_r: bool = False) -> pd.Series:
    """Simule le systeme en temps reel et renvoie p(win) hors echantillon.

    Chaque probabilite renvoyee est produite par un modele qui n'a jamais vu
    ni ce trade ni aucun trade non encore cloture a cette date.

    weight_by_r : si True, pondere en plus par |R| (le poids d'unicite reste
    applique). Un trade qui aurait rapporte/coute beaucoup pese plus dans
    l'entrainement qu'un trade resolu proche de zero.
    """
    ev = events.sort_index()
    Xv = X.loc[ev.index].to_numpy(dtype=float)
    Xv = np.nan_to_num(Xv, nan=0.0, posinf=0.0, neginf=0.0)
    y = ev["label"].to_numpy(dtype=int)
    w = ev["w"].to_numpy(dtype=float) if "w" in ev.columns else np.ones(len(ev))
    if weight_by_r:
        if "R" not in ev.columns:
            raise ValueError("weight_by_r=True necessite une colonne 'R' dans events")
        w = w * ev["R"].abs().to_numpy(dtype=float)
    t_entry = ev.index.to_numpy()
    t1 = ev["t1"].to_numpy()

    proba = np.full(len(ev), np.nan)
    model = None
    n_since_fit = 0

    # file des trades dont le resultat n'est pas encore connu
    pending: list[int] = []
    learned: list[int] = []

    if mode == "online":
        scaler = RunningScaler(Xv.shape[1])
        clf = SGDClassifier(loss="log_loss", alpha=1e-4, learning_rate="adaptive",
                            eta0=0.02, warm_start=True)
        started = False

    for j in range(len(ev)):
        now = t_entry[j]

        # 1) integrer tous les trades cloture avant 'now'
        still_pending = []
        for k in pending:
            if t1[k] <= now:
                learned.append(k)
                if mode == "online":
                    scaler.update(Xv[k])
                    z = scaler.transform(Xv[k]).reshape(1, -1)
                    classes = np.array([0, 1])
                    if not started:
                        if len(set(y[i] for i in learned)) == 2:
                            idx = np.array(learned)
                            Z = np.vstack([scaler.transform(Xv[i]) for i in idx])
                            clf.partial_fit(Z, y[idx], classes=classes,
                                            sample_weight=w[idx])
                            started = True
                    else:
                        clf.partial_fit(z, [y[k]], sample_weight=[w[k]])
                else:
                    n_since_fit += 1
            else:
                still_pending.append(k)
        pending = still_pending

        # 2) predire
        if mode == "online":
            proba[j] = clf.predict_proba(scaler.transform(Xv[j]).reshape(1, -1))[0, 1] \
                if started and len(learned) >= warmup else np.nan
        else:
            if len(learned) >= warmup and (model is None or n_since_fit >= refit_every):
                idx = np.array(learned[-window:] if window else learned)
                if len(set(y[idx])) == 2:
                    model = _fit_lgb(Xv[idx], y[idx], w[idx])
                    n_since_fit = 0
            proba[j] = _predict(model, Xv[j:j + 1])[0] if model is not None else np.nan

        pending.append(j)

    return pd.Series(proba, index=ev.index, name="p_win")


def purged_walk_forward(events: pd.DataFrame, X: pd.DataFrame,
                        n_folds: int = 6, embargo: float = 0.02,
                        weight_by_r: bool = False) -> pd.Series:
    """Walk-forward purge avec embargo — le temoin 'propre' du mode batch.

    weight_by_r : si True, pondere en plus par |R| (voir run_sequential).
    """
    ev = events.sort_index()
    Xv = np.nan_to_num(ev.join(X, rsuffix="_f")[X.columns].to_numpy(float), nan=0.0)
    y = ev["label"].to_numpy(int)
    w = ev["w"].to_numpy(float) if "w" in ev.columns else np.ones(len(ev))
    if weight_by_r:
        if "R" not in ev.columns:
            raise ValueError("weight_by_r=True necessite une colonne 'R' dans events")
        w = w * ev["R"].abs().to_numpy(float)
    t1 = pd.Series(ev["t1"].to_numpy(), index=ev.index)

    proba = np.full(len(ev), np.nan)
    bounds = np.linspace(0, len(ev), n_folds + 2, dtype=int)[1:]

    for f in range(len(bounds) - 1):
        te0, te1 = bounds[f], bounds[f + 1]
        test_start = ev.index[te0]
        # purge : on retire de l'entrainement tout trade encore ouvert au debut du test
        train_mask = (np.arange(len(ev)) < te0) & (t1.to_numpy() <= test_start)
        emb = int(embargo * len(ev))
        train_mask[max(0, te0 - emb):te0] = False
        if train_mask.sum() < 200 or len(set(y[train_mask])) < 2:
            continue
        model = _fit_lgb(Xv[train_mask], y[train_mask], w[train_mask])
        proba[te0:te1] = _predict(model, Xv[te0:te1])

    return pd.Series(proba, index=ev.index, name="p_win_wf")
