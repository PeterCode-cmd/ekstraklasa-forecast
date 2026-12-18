"""Monte Carlo of the rest of the season (league + Polish Cup).

Each simulation draws one set of team strengths from the model's posterior
(Laplace approximation), plays every remaining league game and the remaining
cup ties with those strengths, ranks the final table with the Ekstraklasa
tie-breakers and hands out the European places.

Tie-breakers (regulamin Ekstraklasy, art. 5): points, then among the tied
clubs head-to-head points, head-to-head goal difference, head-to-head goals,
then overall goal difference, goals scored, wins. Anything still level is
broken at random. Multi-club ties are not re-split recursively after the
head-to-head step, which almost never matters.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from .model import DixonColes

KMAX = 10


@njit(cache=True)
def _sample_score(lh, la, rho, u):
    """Inverse-CDF draw from the Dixon-Coles score distribution (truncated)."""
    ph = np.empty(KMAX + 1)
    pa = np.empty(KMAX + 1)
    ph[0] = np.exp(-lh)
    pa[0] = np.exp(-la)
    for k in range(1, KMAX + 1):
        ph[k] = ph[k - 1] * lh / k
        pa[k] = pa[k - 1] * la / k
    total = 0.0
    for i in range(KMAX + 1):
        for j in range(KMAX + 1):
            p = ph[i] * pa[j]
            if i == 0 and j == 0:
                p *= 1 - lh * la * rho
            elif i == 0 and j == 1:
                p *= 1 + lh * rho
            elif i == 1 and j == 0:
                p *= 1 + la * rho
            elif i == 1 and j == 1:
                p *= 1 - rho
            total += p
    target = u * total
    acc = 0.0
    for i in range(KMAX + 1):
        for j in range(KMAX + 1):
            p = ph[i] * pa[j]
            if i == 0 and j == 0:
                p *= 1 - lh * la * rho
            elif i == 0 and j == 1:
                p *= 1 + lh * rho
            elif i == 1 and j == 0:
                p *= 1 + la * rho
            elif i == 1 and j == 1:
                p *= 1 - rho
            acc += p
            if acc >= target:
                return i, j
    return KMAX, KMAX


@njit(cache=True)
def _simulate(n_teams, pts0, gf0, ga0, w0, h2h_pts0, h2h_gd0, h2h_gf0,
              fh, fa, LH, LA, RHO, seed):
    """Returns final position (0-based) and final points for every sim/team."""
    np.random.seed(seed)
    n_sims = LH.shape[0]
    pos = np.empty((n_sims, n_teams), np.int16)
    fpts = np.empty((n_sims, n_teams), np.int16)
    for s in range(n_sims):
        pts = pts0.copy()
        gf = gf0.copy()
        ga = ga0.copy()
        w = w0.copy()
        hp = h2h_pts0.copy()
        hgd = h2h_gd0.copy()
        hgf = h2h_gf0.copy()
        for k in range(fh.shape[0]):
            i, j = fh[k], fa[k]
            x, y = _sample_score(LH[s, k], LA[s, k], RHO[s], np.random.random())
            gf[i] += x
            ga[i] += y
            gf[j] += y
            ga[j] += x
            hgd[i, j] += x - y
            hgd[j, i] += y - x
            hgf[i, j] += x
            hgf[j, i] += y
            if x > y:
                pts[i] += 3
                w[i] += 1
                hp[i, j] += 3
            elif x < y:
                pts[j] += 3
                w[j] += 1
                hp[j, i] += 3
            else:
                pts[i] += 1
                pts[j] += 1
                hp[i, j] += 1
                hp[j, i] += 1
        # composite sort key, most significant first
        key = np.empty(n_teams, np.int64)
        for i in range(n_teams):
            p2 = 0
            d2 = 0
            g2 = 0
            for j in range(n_teams):
                if j != i and pts[j] == pts[i]:
                    p2 += hp[i, j]
                    d2 += hgd[i, j]
                    g2 += hgf[i, j]
            gd = gf[i] - ga[i]
            kk = np.int64(pts[i])                     # < 128
            kk = kk * 128 + p2                        # < 128
            kk = kk * 512 + (d2 + 256)                # |d2| < 256
            kk = kk * 256 + min(g2, 255)
            kk = kk * 1024 + (gd + 512)
            kk = kk * 256 + min(gf[i], 255)
            kk = kk * 64 + w[i]
            kk = kk * 16 + np.random.randint(16)
            key[i] = kk
        order = np.argsort(-key)
        for r in range(n_teams):
            pos[s, order[r]] = r
        for i in range(n_teams):
            fpts[s, i] = pts[i]
    return pos, fpts


# --------------------------------------------------------------------- cup
@dataclass
class Cup:
    """Remaining Polish Cup bracket. ``ties`` are (host, guest) pairs of the
    next round; later rounds are drawn at random; the final is neutral.
    ``tier`` gives the league level (1 = Ekstraklasa) of every club still in."""
    ties: list[tuple[str, str]]
    tier: dict[str, int]
    tier_gap: float = 0.35       # rating drop per league level (log-goals, applied to att and def)
    tier_sd: float = 0.15        # extra uncertainty for clubs we do not model directly


def _cup_winner(cup: Cup, model: DixonColes, th: np.ndarray, rng: np.random.Generator,
                lower: dict[str, tuple[float, float]]) -> str:
    mu, hm, rho, att, dfn = model._unpack(th)

    def strength(t):
        if t in model.teams and cup.tier[t] == 1:
            i = model.index(t)
            return att[i], dfn[i]
        return lower[t]

    def play(h, a, neutral=False):
        ah, dh = strength(h)
        aa, da = strength(a)
        lh = np.exp(mu + (0 if neutral else hm) + ah + da)
        la = np.exp(mu + aa + dh)
        x, y = rng.poisson(lh), rng.poisson(la)
        if x == y:                                   # extra time, then penalties
            x, y = rng.poisson(lh / 3), rng.poisson(la / 3)
            if x == y:
                return h if rng.random() < 0.5 else a
        return h if x > y else a

    alive = [play(h, a) for h, a in cup.ties]
    while len(alive) > 2:
        rng.shuffle(alive)
        nxt = []
        for k in range(0, len(alive), 2):
            h, a = alive[k], alive[k + 1]
            if cup.tier[a] > cup.tier[h]:            # lower-level club hosts
                h, a = a, h
            nxt.append(play(h, a))
        alive = nxt
    return play(alive[0], alive[1], neutral=True) if len(alive) == 2 else alive[0]


# ------------------------------------------------------------------ driver
@dataclass
class SeasonState:
    teams: list[str]
    played: pd.DataFrame      # current-season results
    fixtures: pd.DataFrame    # remaining league games


def simulate(model: DixonColes, state: SeasonState, n_sims: int = 20000, seed: int = 7,
             cup: Cup | None = None, europe_league_spots: int = 4,
             relegated: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    teams = state.teams
    n = len(teams)
    ix = {t: i for i, t in enumerate(teams)}
    pts = np.zeros(n, np.int64)
    gf = np.zeros(n, np.int64)
    ga = np.zeros(n, np.int64)
    w = np.zeros(n, np.int64)
    hp = np.zeros((n, n), np.int64)
    hgd = np.zeros((n, n), np.int64)
    hgf = np.zeros((n, n), np.int64)
    for r in state.played.itertuples():
        i, j, x, y = ix[r.home], ix[r.away], r.hg, r.ag
        gf[i] += x; ga[i] += y; gf[j] += y; ga[j] += x
        hgd[i, j] += x - y; hgd[j, i] += y - x; hgf[i, j] += x; hgf[j, i] += y
        if x > y:
            pts[i] += 3; w[i] += 1; hp[i, j] += 3
        elif x < y:
            pts[j] += 3; w[j] += 1; hp[j, i] += 3
        else:
            pts[i] += 1; pts[j] += 1; hp[i, j] += 1; hp[j, i] += 1

    th = model.sample(n_sims, rng) if model.cov is not None else np.tile(model.theta, (n_sims, 1))
    mi = np.array([model.index(t) for t in teams])
    fh = np.array([ix[t] for t in state.fixtures.home], np.int64)
    fa = np.array([ix[t] for t in state.fixtures.away], np.int64)
    mu, hm, rho = th[:, 0:1], th[:, 1:2], th[:, 2]
    nm = len(model.teams)
    att, dfn = th[:, 3:3 + nm][:, mi], th[:, 3 + nm:3 + 2 * nm][:, mi]
    LH = np.exp(mu + hm + att[:, fh] + dfn[:, fa])
    LA = np.exp(mu + att[:, fa] + dfn[:, fh])
    pos, fpts = _simulate(n, pts, gf, ga, w, hp, hgd, hgf, fh, fa,
                          np.ascontiguousarray(LH), np.ascontiguousarray(LA),
                          np.ascontiguousarray(rho), seed)

    # cup
    winners = None
    if cup is not None and cup.ties:
        lower = {}
        clubs = sorted({c for tie in cup.ties for c in tie})
        winners = []
        for s in range(n_sims):
            for c in clubs:
                if cup.tier[c] > 1 or c not in model.teams:
                    off = cup.tier_gap * (cup.tier[c] - 1) + rng.normal(0, cup.tier_sd)
                    lower[c] = (-off, off)
            winners.append(_cup_winner(cup, model, th[s], rng, lower))
        winners = np.array(winners)

    # Europe: champion + cup winner + league places 2..europe_league_spots;
    # if the cup winner already qualifies through the league, the next place moves up.
    europe = pos < europe_league_spots
    league_phase = pos == 0
    if winners is not None:
        for t, i in ix.items():
            cw = winners == t
            league_phase[cw, i] = True
        cup_in_top = np.zeros(n_sims, bool)
        for t, i in ix.items():
            cw = winners == t
            cup_in_top |= cw & (pos[:, i] < europe_league_spots)
            europe[cw, i] = True
        europe |= (pos == europe_league_spots) & cup_in_top[:, None]
        # Champion also wins the cup: the cup's slot (and its guaranteed league
        # phase) goes to the best-placed club not yet qualified, i.e. 2nd place.
        double = np.zeros(n_sims, bool)
        for t, i in ix.items():
            double |= (winners == t) & (pos[:, i] == 0)
        league_phase |= (pos == 1) & double[:, None]

    res = pd.DataFrame(dict(
        team=teams,
        pts_now=pts, played=np.bincount(np.array([ix[t] for t in state.played.home] +
                                                 [ix[t] for t in state.played.away], np.int64), minlength=n),
        gd_now=gf - ga, gf_now=gf,
        xpts=fpts.mean(0),
        p_title=(pos == 0).mean(0),
        p_top2=(pos < 2).mean(0),
        p_top4=(pos < 4).mean(0),
        p_top5=(pos < 5).mean(0),
        p_europe=europe.mean(0),
        p_league_phase=league_phase.mean(0),
        p_relegation=(pos >= n - relegated).mean(0),
        exp_pos=pos.mean(0) + 1,
    ))
    res = res.sort_values(["pts_now", "gd_now", "gf_now"], ascending=False).reset_index(drop=True)
    out = {"table": res, "position_probs": pd.DataFrame(
        np.stack([(pos == k).mean(0) for k in range(n)], 1), index=teams,
        columns=[str(k + 1) for k in range(n)])}
    if winners is not None:
        vc = pd.Series(winners).value_counts(normalize=True)
        out["cup"] = vc.rename("p_cup").rename_axis("team").reset_index()
    return out
