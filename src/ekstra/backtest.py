"""Walk-forward backtests.

1. Match level: before every matchday, refit on everything played so far and
   predict that matchday. Score with RPS (lower is better) and log loss. This
   is also how the hyper-parameters are chosen (grid search on 2024/25 and
   2025/26 only; 2026/27 so far is kept as an out-of-sample check).
   The bar to clear is the betting market: closing odds (de-margined) on the
   very same games.
2. Table level: replay past seasons from several points in time, simulate the
   rest of the season and check whether "70%" really happens ~70% of the time
   (reliability of the full position distribution, plus Brier scores for
   title / top 4 / relegation).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .model import DixonColes, Params, newcomers_for, rps
from .simulate import SeasonState, simulate

BACKTEST_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]


def _outcome(df):
    return np.select([df.hg > df.ag, df.hg == df.ag], [0, 1], 2)


def matchday_blocks(m: pd.DataFrame, season: str):
    s = m[m.season == season]
    for rnd, g in s.groupby("round"):
        yield rnd, g.date.min(), g


# ---------------------------------------------------------------- baselines
def elo_probs(m: pd.DataFrame, season: str, k=8.0, home=65.0, carry=0.6):
    """Classic Elo (ratings regressed 20% to the mean between seasons, newcomers
    start 100 below average). Draw probability = draw rate of past data.
    K, home advantage and carry-over were grid-searched like the main model."""
    rows = []
    r: dict[str, float] = {}
    last_season = None
    draw_rate = 0.27
    past = []
    for x in m.sort_values("date", kind="stable").itertuples():
        if x.season != last_season:
            if last_season is not None:
                r = {t: 1500 + carry * (v - 1500) for t, v in r.items()}
            teams = set(m[m.season == x.season].home)
            for t in teams - set(r):
                r[t] = 1400.0
            last_season = x.season
            if past:
                draw_rate = np.mean([o == 1 for o in past])
        e = 1 / (1 + 10 ** (-(r[x.home] + home - r[x.away]) / 400))
        if x.season == season:
            ph = max(e - draw_rate / 2, 0.02)
            pa = max(1 - e - draw_rate / 2, 0.02)
            p = np.array([ph, draw_rate, pa])
            rows.append(p / p.sum())
        o = 0 if x.hg > x.ag else (1 if x.hg == x.ag else 2)
        past.append(o)
        s = {0: 1.0, 1: 0.5, 2: 0.0}[o]
        g = np.log1p(abs(x.hg - x.ag)) + 1        # goal-difference multiplier
        r[x.home] += k * g * (s - e)
        r[x.away] -= k * g * (s - e)
    return np.array(rows)


def match_backtest(m: pd.DataFrame, params: Params, seasons=BACKTEST_SEASONS) -> pd.DataFrame:
    out = []
    for season in seasons:
        teams = sorted(set(m[m.season == season].home))
        new = newcomers_for(m, season, teams)
        for rnd, asof, g in matchday_blocks(m, season):
            dc = DixonColes(params).fit(m, asof, new, teams=teams, hessian=False)
            p = dc.probs_1x2(list(g.home), list(g.away))
            out.append(pd.DataFrame(dict(season=season, round=rnd, date=g.date.values,
                                         home=g.home.values, away=g.away.values,
                                         ph=p[:, 0], pd=p[:, 1], pa=p[:, 2], outcome=_outcome(g))))
    return pd.concat(out, ignore_index=True)


def score(df: pd.DataFrame, cols=("ph", "pd", "pa")) -> dict:
    P = df[list(cols)].to_numpy()
    o = df.outcome.to_numpy()
    return dict(rps=float(rps(P, o).mean()),
                logloss=float(-np.log(P[np.arange(len(o)), o]).mean()),
                n=int(len(o)))


def grid_search(m: pd.DataFrame, grid: dict) -> pd.DataFrame:
    rows = []
    keys = list(grid)
    for vals in itertools.product(*grid.values()):
        p = Params(**dict(zip(keys, vals)))
        bt = match_backtest(m, p)
        rows.append({**dict(zip(keys, vals)), **score(bt)})
    return pd.DataFrame(rows).sort_values("rps").reset_index(drop=True)


def baselines(m: pd.DataFrame, seasons=BACKTEST_SEASONS) -> pd.DataFrame:
    rows = []
    for season in seasons:
        s = m[m.season == season].sort_values("date", kind="stable")
        o = _outcome(s)
        prev = m[m.date < s.date.min()]
        po = _outcome(prev)
        freq = np.bincount(po, minlength=3) / len(po)
        rows.append(dict(model="base rates (home/draw/away)", season=season,
                         **score(pd.DataFrame(dict(ph=freq[0], pd=freq[1], pa=freq[2], outcome=o)))))
        e = elo_probs(m, season)
        rows.append(dict(model="Elo", season=season,
                         **score(pd.DataFrame(dict(ph=e[:, 0], pd=e[:, 1], pa=e[:, 2], outcome=o)))))
    return pd.DataFrame(rows)


def bookmakers(bt: pd.DataFrame, odds: pd.DataFrame) -> list[dict]:
    """Model vs closing odds on exactly the same games."""
    x = bt.merge(odds, on=["season", "home", "away"], how="inner")
    rows = []
    for tag, name in [("avg", "Closing odds, market average"), ("pin", "Closing odds, Pinnacle")]:
        y = x.dropna(subset=[f"{tag}_h"])
        if len(y) == 0:
            continue
        mk = score(pd.DataFrame(dict(ph=y[f"{tag}_h"], pd=y[f"{tag}_d"], pa=y[f"{tag}_a"], outcome=y.outcome)))
        me = score(y)
        rows.append(dict(benchmark=name, n=mk["n"], market_rps=mk["rps"], model_rps=me["rps"],
                         market_logloss=mk["logloss"], model_logloss=me["logloss"]))
    return rows


# --------------------------------------------------------------- table level
def table_backtest(m: pd.DataFrame, params: Params, checkpoints=(0, 6, 12, 17, 23, 28, 32),
                   n_sims=5000, uncertainty=True, seasons=BACKTEST_SEASONS) -> pd.DataFrame:
    """For each season x checkpoint: P(team finishes k-th) vs what happened."""
    rows = []
    for season in seasons:
        s = m[m.season == season]
        teams = sorted(set(s.home))
        new = newcomers_for(m, season, teams)
        # actual final table: points, GD, GF (tie-breaks applied by the simulator on zero remaining games)
        final = simulate(DixonColes(params).fit(m, s.date.max() + pd.Timedelta(days=1), new, teams=teams),
                         SeasonState(teams, s, s.iloc[:0]), n_sims=1)["position_probs"]
        actual = final.idxmax(axis=1).astype(int)
        dates = sorted(s.groupby("round").date.min())
        for cp in checkpoints:
            asof = dates[cp] if cp < len(dates) else s.date.max()
            dc = DixonColes(params).fit(m, asof, new, teams=teams, hessian=uncertainty)
            played, rest = s[s.date < asof], s[s.date >= asof]
            res = simulate(dc, SeasonState(teams, played, rest), n_sims=n_sims, seed=11)
            pp = res["position_probs"]
            for t in teams:
                for k in range(1, len(teams) + 1):
                    rows.append(dict(season=season, checkpoint=cp, team=t, pos=k,
                                     p=float(pp.loc[t, str(k)]), hit=int(actual[t] == k)))
    return pd.DataFrame(rows)


def table_scores(tb: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        by_team = g.groupby(["season", "team"])
        title = by_team.apply(lambda x: (x.loc[x.pos == 1, "p"].sum(), x.loc[x.pos == 1, "hit"].sum()))
        top4 = by_team.apply(lambda x: (x.loc[x.pos <= 4, "p"].sum(), x.loc[x.pos <= 4, "hit"].sum()))
        rel = by_team.apply(lambda x: (x.loc[x.pos >= 16, "p"].sum(), x.loc[x.pos >= 16, "hit"].sum()))
        b = lambda s: float(np.mean([(p - h) ** 2 for p, h in s]))
        hit_p = g.loc[g.hit == 1, "p"].clip(1e-4)
        return pd.Series(dict(brier_title=b(title), brier_top4=b(top4), brier_relegation=b(rel),
                              logloss_position=float(-np.log(hit_p).mean())))
    return tb.groupby("checkpoint").apply(agg)


def reliability(tb: pd.DataFrame, bins=(0, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001)) -> pd.DataFrame:
    x = tb.assign(bin=pd.cut(tb.p, bins, right=False))
    r = x.groupby("bin", observed=True).agg(pred=("p", "mean"), freq=("hit", "mean"), n=("hit", "size"))
    return r.reset_index(drop=True)


# ------------------------------------------------- honest (rolling) tuning
MODEL_GRID = dict(half_life=[180, 365, 730, 1460], prior_sd=[0.1, 0.15, 0.2, 0.3], promoted=[0.0, 0.1, 0.2])
ELO_GRID = dict(k=[8.0, 12.0, 16.0, 24.0], home=[40.0, 65.0, 90.0], carry=[0.6, 0.8, 1.0])


def rolling_tuning(m: pd.DataFrame, odds: pd.DataFrame | None, seasons=BACKTEST_SEASONS) -> dict:
    """Each season is predicted with the settings that scored best on the seasons
    *before* it, for the model and for Elo alike. The first season only serves as
    tuning data. This is the number to quote; the plain backtest above reuses the
    seasons it was tuned on."""
    keys = list(MODEL_GRID)
    per = {}                                   # (params) -> season -> predictions
    for vals in itertools.product(*MODEL_GRID.values()):
        bt = match_backtest(m, Params(**dict(zip(keys, vals))), seasons=seasons)
        per[vals] = {s: g for s, g in bt.groupby("season")}
    ekeys = list(ELO_GRID)
    elo = {}
    for vals in itertools.product(*ELO_GRID.values()):
        kw = dict(zip(ekeys, vals))
        elo[vals] = {}
        for s in seasons:
            g = per[next(iter(per))][s]
            e = elo_probs(m, s, **kw)
            ss = m[m.season == s].sort_values("date", kind="stable")
            e = pd.DataFrame(dict(home=ss.home.values, away=ss.away.values, eh=e[:, 0], ed=e[:, 1], ea=e[:, 2]))
            elo[vals][s] = g[["season", "home", "away", "outcome"]].merge(e, on=["home", "away"])

    def rps_of(df, c):
        return score(df.rename(columns=dict(zip(c, ["ph", "pd", "pa"]))))["rps"]

    picked, model_out, elo_out = [], [], []
    for k, s in enumerate(seasons[1:], 1):
        past = seasons[:k]
        best = min(per, key=lambda v: np.mean([rps_of(per[v][p], ["ph", "pd", "pa"]) for p in past]))
        ebest = min(elo, key=lambda v: np.mean([rps_of(elo[v][p], ["eh", "ed", "ea"]) for p in past]))
        picked.append(dict(season=s, **dict(zip(keys, best)), **{f"elo_{a}": b for a, b in zip(ekeys, ebest)}))
        model_out.append(per[best][s])
        elo_out.append(elo[ebest][s])
    mo = pd.concat(model_out, ignore_index=True)
    eo = pd.concat(elo_out, ignore_index=True)
    rows = [dict(model="Dixon-Coles (this repo)", **score(mo)),
            dict(model="Elo", **score(eo.rename(columns=dict(eh="ph", ed="pd", ea="pa"))))]
    if odds is not None:
        x = mo.merge(odds, on=["season", "home", "away"])
        rows.append(dict(model="Closing odds (market average)", **score(x.assign(ph=x.avg_h, pd=x.avg_d, pa=x.avg_a))))
    base = baselines(m, seasons=seasons[1:]).query("model.str.startswith('base')")
    rows.append(dict(model="base rates (home/draw/away)", rps=float((base.rps * base.n).sum() / base.n.sum()),
                     logloss=float((base.logloss * base.n).sum() / base.n.sum()), n=int(base.n.sum())))
    return dict(seasons=f"{seasons[1][:4]}/{seasons[1][5:]}–{seasons[-1][:4]}/{seasons[-1][5:]}",
                picked=picked, scores=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
