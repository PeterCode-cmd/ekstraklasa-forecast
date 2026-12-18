"""Current forecast + the same forecast replayed after every round so far."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT
from .model import DixonColes, Params, newcomers_for
from .simulate import Cup, SeasonState, simulate

CONFIG = ROOT / "config"


def load_config():
    season = json.loads((CONFIG / "season.json").read_text(encoding="utf-8"))
    c = json.loads((CONFIG / "cup.json").read_text(encoding="utf-8"))
    cup = Cup(ties=[tuple(t) for t in c["ties"]], tier=c["tier"],
              tier_gap=c.get("tier_gap", 0.3), tier_sd=c.get("tier_sd", 0.15))
    return season, cup


def round_ends(cur: pd.DataFrame) -> pd.Series:
    """Last day of every round, ignoring games postponed by more than 10 days."""
    ends = {}
    for r, g in cur.groupby("round"):
        med = g.date.median()
        ends[r] = g.date[g.date <= med + pd.Timedelta(days=10)].max()
    return pd.Series(ends).sort_index()


def run_at(m, fx_all, season, teams, asof, params, n_sims, cup=None, seed=7, cfg=None):
    new = newcomers_for(m, season, teams)
    dc = DixonColes(params).fit(m, asof, new, teams=teams)
    cur = m[m.season == season]
    played = cur[cur.date < asof]
    rest = pd.concat([cur[cur.date >= asof][["home", "away"]], fx_all[["home", "away"]]], ignore_index=True)
    out = simulate(dc, SeasonState(teams, played, rest), n_sims=n_sims, seed=seed, cup=cup,
                   europe_league_spots=cfg["europe_league_spots"], relegated=cfg["relegated"])
    out["model"] = dc
    return out


def run(n_sims: int | None = None, history_sims: int = 10000) -> dict:
    from .data import load
    cfg, cup = load_config()
    season = cfg["season"]
    params = Params(**cfg["model"])
    n_sims = n_sims or cfg["n_sims"]
    m, fx = load()
    cur = m[m.season == season]
    teams = sorted(set(cur.home) | set(fx.home))
    now = cur.date.max() + pd.Timedelta(days=1)

    latest = run_at(m, fx, season, teams, now, params, n_sims, cup=cup, cfg=cfg)

    # replay: forecast as it would have looked after each round
    ends = round_ends(cur)
    hist = []
    checkpoints = [("0", cur.date.min())] + [(str(r), d + pd.Timedelta(days=1)) for r, d in ends.items()]
    checkpoints[-1] = (checkpoints[-1][0], now)   # latest point = everything played so far
    for label, asof in checkpoints:
        o = run_at(m, fx, season, teams, asof, params, history_sims, cup=None, seed=3, cfg=cfg)
        t = o["table"].set_index("team")
        for team in teams:
            hist.append(dict(after_round=int(label), asof=str(asof.date()), team=team,
                             p_title=t.loc[team, "p_title"], p_top4=t.loc[team, "p_top4"],
                             p_relegation=t.loc[team, "p_relegation"], xpts=t.loc[team, "xpts"],
                             pts=int(t.loc[team, "pts_now"])))
    hist = pd.DataFrame(hist)

    # change vs the previous round (league-only numbers are comparable; Europe needs the cup)
    last_round = int(ends.index.max())
    # Same number of simulations and the same random numbers as the latest run,
    # so the arrows show what changed on the pitch, not Monte Carlo noise.
    prev_asof = checkpoints[-2][1]
    prev = run_at(m, fx, season, teams, prev_asof, params, n_sims, cup=None, seed=7, cfg=cfg)
    prev = prev["table"].set_index("team")
    tab = latest["table"].copy()
    for col in ["p_title", "p_top4", "p_relegation", "xpts"]:
        tab[f"d_{col}"] = tab[col].to_numpy() - prev.loc[tab.team, col].to_numpy()

    latest_cup = latest.get("cup")
    return dict(table=tab, positions=latest["position_probs"], cup=latest_cup, history=hist,
                ratings=latest["model"].ratings().query("team in @teams").reset_index(drop=True),
                asof=str(now.date()), last_round=last_round, n_sims=n_sims, played=len(cur),
                remaining=len(fx), season=season)
