"""Dixon-Coles team-strength model with time decay and a Gaussian prior.

log E[home goals] = mu + home + att[h] + dfn[a]
log E[away goals] = mu        + att[a] + dfn[h]

* ``dfn`` is "goals conceded" strength (higher = worse defence).
* Each match is weighted by ``0.5 ** (age_days / half_life)``.
* Ratings are shrunk towards a prior mean (0 for teams that were in the league
  last season, ``promoted`` offset for newcomers) with a ridge penalty, i.e. we
  take the MAP estimate under a Gaussian prior. That penalty is what keeps a
  promoted team with three games from being rated as the best in Europe.
* The low-score correction ``rho`` is the usual Dixon & Coles (1997) tau.
* ``sample()`` draws parameters from the Laplace approximation of the
  posterior, so the season simulation carries rating uncertainty, not just
  match luck. Without that, mid-season title odds come out too confident.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


@dataclass
class Params:
    half_life: float = 240.0      # days
    prior_sd: float = 0.30        # sd of the Gaussian prior on att / def
    promoted: float = 0.20        # newcomers start this much worse (in att and in def)


@dataclass
class DixonColes:
    params: Params = field(default_factory=Params)
    teams: list[str] = field(default_factory=list)
    theta: np.ndarray | None = None
    cov: np.ndarray | None = None

    # parameter vector: [mu, home, rho, att(n), dfn(n)]
    def _unpack(self, th):
        n = len(self.teams)
        return th[0], th[1], th[2], th[3:3 + n], th[3 + n:3 + 2 * n]

    def fit(self, matches: pd.DataFrame, asof: pd.Timestamp, newcomers: set[str] = frozenset(),
            teams: list[str] | None = None, hessian: bool = True) -> "DixonColes":
        p = self.params
        m = matches[matches.date < asof]
        self.teams = sorted(set(teams or []) | set(m.home) | set(m.away))
        idx = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        h = m.home.map(idx).to_numpy()
        a = m.away.map(idx).to_numpy()
        x = m.hg.to_numpy(float)
        y = m.ag.to_numpy(float)
        age = (asof - m.date).dt.days.to_numpy(float)
        w = 0.5 ** (age / p.half_life)

        prior = np.zeros(2 * n)
        for t in newcomers:
            if t in idx:
                prior[idx[t]] = -p.promoted       # attack worse
                prior[n + idx[t]] = p.promoted    # concede more
        lam_pen = 1.0 / (2 * p.prior_sd ** 2)

        is00 = (x == 0) & (y == 0)
        is01 = (x == 0) & (y == 1)
        is10 = (x == 1) & (y == 0)
        is11 = (x == 1) & (y == 1)

        def f(th):
            mu, hm, rho, att, dfn = self._unpack(th)
            ll_h = mu + hm + att[h] + dfn[a]
            ll_a = mu + att[a] + dfn[h]
            lh, la = np.exp(ll_h), np.exp(ll_a)
            # poisson part (constants dropped)
            ll = x * ll_h - lh + y * ll_a - la
            g_h = x - lh                       # d ll / d log lh
            g_a = y - la
            g_rho = np.zeros_like(x)
            # tau corrections
            t00 = 1 - lh * la * rho
            t01 = 1 + lh * rho
            t10 = 1 + la * rho
            t11 = 1 - rho
            if np.any(t00[is00] <= 0) or np.any(t01[is01] <= 0) or np.any(t10[is10] <= 0) or t11 <= 0:
                return 1e10, np.zeros_like(th)
            ll = ll + np.where(is00, np.log(np.where(is00, t00, 1)), 0) \
                + np.where(is01, np.log(np.where(is01, t01, 1)), 0) \
                + np.where(is10, np.log(np.where(is10, t10, 1)), 0) \
                + np.where(is11, np.log(t11), 0)
            k00 = np.where(is00, -lh * la * rho / np.where(is00, t00, 1), 0)
            g_h = g_h + k00 + np.where(is01, lh * rho / np.where(is01, t01, 1), 0)
            g_a = g_a + k00 + np.where(is10, la * rho / np.where(is10, t10, 1), 0)
            g_rho = np.where(is00, -lh * la / np.where(is00, t00, 1), 0) \
                + np.where(is01, lh / np.where(is01, t01, 1), 0) \
                + np.where(is10, la / np.where(is10, t10, 1), 0) \
                + np.where(is11, -1 / t11, 0)
            g_h, g_a, g_rho, ll = w * g_h, w * g_a, w * g_rho, w * ll

            r = th[3:] - prior
            nll = -ll.sum() + lam_pen * (r @ r)
            grad = np.empty_like(th)
            grad[0] = -(g_h.sum() + g_a.sum())
            grad[1] = -g_h.sum()
            grad[2] = -g_rho.sum()
            grad[3:3 + n] = -(np.bincount(h, g_h, n) + np.bincount(a, g_a, n))
            grad[3 + n:] = -(np.bincount(a, g_h, n) + np.bincount(h, g_a, n))
            grad[3:] += 2 * lam_pen * r
            return nll, grad

        th0 = np.concatenate([[np.log(1.3), 0.25, -0.05], prior])
        res = minimize(f, th0, jac=True, method="L-BFGS-B",
                       bounds=[(None, None), (None, None), (-0.2, 0.2)] + [(None, None)] * (2 * n))
        self.theta = res.x
        self._f = f
        if hessian:
            self.cov = np.linalg.inv(self._hessian(res.x))
        return self

    def _hessian(self, th, eps=1e-5):
        k = len(th)
        H = np.empty((k, k))
        for i in range(k):
            e = np.zeros(k)
            e[i] = eps
            H[i] = (self._f(th + e)[1] - self._f(th - e)[1]) / (2 * eps)
        H = (H + H.T) / 2
        # rho sits close to its bound sometimes; keep the matrix invertible
        return H + np.eye(k) * 1e-6

    # ------------------------------------------------------------ predictions
    def index(self, team: str) -> int:
        return self.teams.index(team)

    def rates(self, home: np.ndarray, away: np.ndarray, th: np.ndarray | None = None):
        th = self.theta if th is None else th
        mu, hm, rho, att, dfn = self._unpack(th)
        return np.exp(mu + hm + att[home] + dfn[away]), np.exp(mu + att[away] + dfn[home]), rho

    def score_matrix(self, lh, la, rho, kmax=10):
        """P(home=i, away=j) for i, j <= kmax, with the DC tau correction."""
        g = np.arange(kmax + 1)
        P = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        P[0, 0] *= 1 - lh * la * rho
        P[0, 1] *= 1 + lh * rho
        P[1, 0] *= 1 + la * rho
        P[1, 1] *= 1 - rho
        return P / P.sum()

    def probs_1x2(self, home: list[str], away: list[str]) -> np.ndarray:
        hi = np.array([self.index(t) for t in home])
        ai = np.array([self.index(t) for t in away])
        lh, la, rho = self.rates(hi, ai)
        out = np.empty((len(hi), 3))
        for k in range(len(hi)):
            P = self.score_matrix(lh[k], la[k], rho)
            out[k] = [np.tril(P, -1).sum(), np.trace(P), np.triu(P, 1).sum()]
        return out

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.multivariate_normal(self.theta, self.cov, size=n, method="cholesky")

    def ratings(self) -> pd.DataFrame:
        mu, hm, rho, att, dfn = self._unpack(self.theta)
        sd = np.sqrt(np.diag(self.cov)) if self.cov is not None else np.full(len(self.theta), np.nan)
        n = len(self.teams)
        r = pd.DataFrame(dict(team=self.teams, att=att, dfn=dfn,
                              att_sd=sd[3:3 + n], dfn_sd=sd[3 + n:]))
        # one-number summary: expected goal difference per game vs an average team on neutral ground
        base = np.exp(mu + hm / 2)
        r["rating"] = base * (np.exp(att) - np.exp(dfn))
        return r.sort_values("rating", ascending=False).reset_index(drop=True)


def newcomers_for(matches: pd.DataFrame, season: str, teams: set[str]) -> set[str]:
    """Teams that did not play the previous Ekstraklasa season."""
    seasons = sorted(matches.season.unique())
    if season not in seasons or seasons.index(season) == 0:
        return set()
    prev = seasons[seasons.index(season) - 1]
    p = matches[matches.season == prev]
    return set(teams) - set(p.home) - set(p.away)


def rps(probs: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """Ranked probability score for ordered 1X2 outcomes (0=home,1=draw,2=away)."""
    o = np.zeros_like(probs)
    o[np.arange(len(outcome)), outcome] = 1
    c = np.cumsum(probs, 1)[:, :2] - np.cumsum(o, 1)[:, :2]
    return (c ** 2).sum(1) / 2
