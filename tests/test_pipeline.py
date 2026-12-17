import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from ekstra import data
from ekstra.model import DixonColes, Params, rps
from ekstra.simulate import Cup, SeasonState, simulate


@pytest.fixture(scope="module")
def matches():
    return data.load()


def test_every_season_is_a_double_round_robin(matches):
    m, fx = matches
    data.check_round_robin(m[m.season != "2026-27"])
    data.check_round_robin(m[m.season == "2026-27"], fx)
    assert m.groupby("season").size().loc[["2023-24", "2024-25", "2025-26"]].eq(306).all()


def test_current_table_matches_published_standings(matches):
    # checked by hand against futbol24 on 18 Dec 2026
    m, _ = matches
    t = data.table(m[(m.season == "2026-27") & (m.date <= "2026-12-17")])
    assert t.loc["Lech Poznań", ["played", "points", "goals_for", "goals_against"]].tolist() == [18, 40, 42, 20]
    assert t.loc["Wieczysta Kraków", ["points", "goals_for", "goals_against"]].tolist() == [14, 24, 35]
    assert t.played.eq(18).all()


def test_gradient_is_correct(matches):
    m, _ = matches
    dc = DixonColes(Params()).fit(m, pd.Timestamp("2025-06-01"), hessian=False)
    th = dc.theta + 0.02
    assert check_grad(lambda z: dc._f(z)[0], lambda z: dc._f(z)[1], th) < 1e-3


def test_model_recovers_known_strengths():
    rng = np.random.default_rng(0)
    teams = [f"T{i}" for i in range(10)]
    att = np.linspace(-0.4, 0.4, 10)
    dfn = -att / 2
    rows = []
    day = pd.Timestamp("2024-01-01")
    for rep in range(8):
        for i in range(10):
            for j in range(10):
                if i != j:
                    lh = np.exp(0.15 + 0.25 + att[i] + dfn[j])
                    la = np.exp(0.15 + att[j] + dfn[i])
                    rows.append(dict(season="x", date=day, home=teams[i], away=teams[j],
                                     hg=rng.poisson(lh), ag=rng.poisson(la)))
    m = pd.DataFrame(rows)
    dc = DixonColes(Params(half_life=1e9, prior_sd=5.0, promoted=0)).fit(m, day + pd.Timedelta(days=1))
    est = dc.ratings().set_index("team").loc[teams, "att"].to_numpy()
    assert np.corrcoef(est, att)[0, 1] > 0.95
    # home advantage = log(home goals / away goals) in a balanced schedule
    assert dc.theta[1] == pytest.approx(np.log(m.hg.mean() / m.ag.mean()), abs=0.02)


def _tiny_state():
    teams = ["A", "B", "C", "D"]
    played = pd.DataFrame(dict(home=["A", "B", "C", "D", "A", "C"], away=["B", "A", "D", "C", "C", "A"],
                               hg=[1, 0, 2, 0, 0, 3], ag=[0, 0, 0, 0, 3, 0]))
    return teams, played


def _flat_model(teams, k=0.0):
    dc = DixonColes(Params())
    dc.teams = teams
    n = len(teams)
    dc.theta = np.concatenate([[np.log(1.3), 0.25, 0.0], np.zeros(n), np.zeros(n)])
    dc.cov = None
    return dc


def test_head_to_head_breaks_ties():
    # A and C both on 6 pts... A beat B, C beat D, C thrashed A twice -> C above A on h2h
    teams = ["A", "B", "C", "D"]
    played = pd.DataFrame(dict(home=["A", "C", "A", "C", "B", "D"], away=["B", "D", "C", "A", "D", "B"],
                               hg=[9, 1, 0, 1, 0, 0], ag=[0, 0, 1, 0, 0, 0]))
    # A: 3 (vs B), C: 3+3+3 = 9 -> make it a tie: give A two more wins via extra games vs D
    played = pd.concat([played, pd.DataFrame(dict(home=["A", "D"], away=["D", "A"], hg=[5, 0], ag=[0, 1]))])
    res = simulate(_flat_model(teams), SeasonState(teams, played, played.iloc[:0]), n_sims=1)
    pos = res["position_probs"].idxmax(axis=1).astype(int)
    tab = res["table"].set_index("team")
    assert tab.loc["A", "pts_now"] == tab.loc["C", "pts_now"] == 9
    assert tab.loc["A", "gd_now"] > tab.loc["C", "gd_now"]       # A has the better goal difference...
    assert pos["C"] < pos["A"]                                     # ...but C wins the head-to-head


def test_probabilities_are_coherent(matches):
    m, fx = matches
    cur = m[m.season == "2026-27"]
    teams = sorted(set(cur.home))
    dc = DixonColes(Params()).fit(m, cur.date.max() + pd.Timedelta(days=1), teams=teams)
    cup = Cup(ties=[("Polonia Warszawa", "Jagiellonia Białystok"), ("Ruch Chorzów", "Górnik Zabrze")],
              tier={"Polonia Warszawa": 2, "Jagiellonia Białystok": 1, "Ruch Chorzów": 2, "Górnik Zabrze": 1})
    res = simulate(dc, SeasonState(teams, cur, fx), n_sims=3000, cup=cup)
    t = res["table"]
    assert t.p_title.sum() == pytest.approx(1)
    assert t.p_relegation.sum() == pytest.approx(3)
    assert np.allclose(res["position_probs"].sum(axis=1), 1)
    assert (t.p_top2 >= t.p_title).all() and (t.p_top4 >= t.p_top2).all()
    # Europe: 4 league places + cup winner, 5 clubs every season
    europe_from_league = t.p_europe.sum()
    outsiders = res["cup"].query("team not in @teams").p_cup.sum()
    assert europe_from_league + outsiders == pytest.approx(5, abs=1e-9)
    assert res["cup"].p_cup.sum() == pytest.approx(1)


def test_rps():
    p = np.array([[1, 0, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3]])
    assert rps(p, np.array([0, 2, 1])).tolist() == pytest.approx([0, 0, 1 / 9])
    assert rps(np.array([[0, 0, 1]]), np.array([0]))[0] == pytest.approx(1)
