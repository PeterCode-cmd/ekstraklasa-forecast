"""Load Ekstraklasa results from the raw sources into one tidy table.

Sources
-------
* openfootball/europe (CC0)  -> 2023/24 (and 2024/25, used only as a cross-check)
* Transfermarkt dataset (dcaribou/transfermarkt-datasets, CC0) -> 2024/25, 2025/26
* football-data.co.uk -> 2018/19 to 2022/23 results, plus closing betting
  odds for every season (used only as a benchmark, never as a model input;
  the raw file is downloaded, not committed)
* current season -> a JSON feed with every team's match history and the
  remaining fixtures (see README for where it comes from); we keep only the
  derived results CSV in the repo.

Everything ends up as ``data/matches.csv`` (finished games) and
``data/fixtures.csv`` (games still to play in the current season).
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
CURRENT_SEASON = "2026-27"

# canonical names (Polish spelling, no sponsor / legal-form noise)
_ALIASES = {
    "ks cracovia": "Cracovia",
    "cracovia": "Cracovia",
    "fks stal mielec": "Stal Mielec",
    "stal mielec": "Stal Mielec",
    "gks gieksa katowice spolka akcyjna": "GKS Katowice",
    "gks katowice": "GKS Katowice",
    "gornik zabrze": "Górnik Zabrze",
    "jagiellonia bialystok": "Jagiellonia Białystok",
    "korona kielce": "Korona Kielce",
    "lech poznan": "Lech Poznań",
    "lechia gdansk": "Lechia Gdańsk",
    "legia warszawa": "Legia Warszawa",
    "morski zwiazkowy klub sportowy arka gdynia spolka akcyjna": "Arka Gdynia",
    "arka gdynia": "Arka Gdynia",
    "motor lublin": "Motor Lublin",
    "motor lublin spolka akcyjna": "Motor Lublin",
    "piast gliwice": "Piast Gliwice",
    "pogon szczecin": "Pogoń Szczecin",
    "puszcza niepolomice": "Puszcza Niepołomice",
    "radomiak radom": "Radomiak Radom",
    "rakow czestochowa": "Raków Częstochowa",
    "ruch chorzow": "Ruch Chorzów",
    "slask wroclaw": "Śląsk Wrocław",
    "termalica bruk-bet nieciecza klub sportowy": "Bruk-Bet Termalica",
    "bruk-bet termalica nieciecza": "Bruk-Bet Termalica",
    "warta poznan": "Warta Poznań",
    "widzew lodz": "Widzew Łódź",
    "wisla plock": "Wisła Płock",
    "wisla krakow": "Wisła Kraków",
    "wieczysta krakow": "Wieczysta Kraków",
    "zaglebie lubin": "Zagłębie Lubin",
    "lks lodz": "ŁKS Łódź",
    # football-data.co.uk spellings
    "gornik z.": "Górnik Zabrze",
    "jagiellonia": "Jagiellonia Białystok",
    "legia": "Legia Warszawa",
    "puszcza": "Puszcza Niepołomice",
    "rakow": "Raków Częstochowa",
    "termalica b-b.": "Bruk-Bet Termalica",
    "wisla": "Wisła Kraków",
    "zaglebie": "Zagłębie Lubin",
    "legnica": "Miedź Legnica",
    "leczna": "Górnik Łęczna",
    "zaglebie sosnowiec": "Zagłębie Sosnowiec",
    "podbeskidzie": "Podbeskidzie Bielsko-Biała",
}

SHORT = {
    "Jagiellonia Białystok": "Jagiellonia", "Raków Częstochowa": "Raków", "Lech Poznań": "Lech",
    "Legia Warszawa": "Legia", "Górnik Zabrze": "Górnik", "Pogoń Szczecin": "Pogoń",
    "Zagłębie Lubin": "Zagłębie", "Piast Gliwice": "Piast", "Korona Kielce": "Korona",
    "Widzew Łódź": "Widzew", "Motor Lublin": "Motor", "Radomiak Radom": "Radomiak",
    "Śląsk Wrocław": "Śląsk", "Wisła Płock": "Wisła Płock", "Wisła Kraków": "Wisła Kraków",
    "Wieczysta Kraków": "Wieczysta", "GKS Katowice": "GKS Katowice", "Cracovia": "Cracovia",
}


def _fold(s: str) -> str:
    s = s.replace("ł", "l").replace("Ł", "L")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s.lower()).strip()


def canon(name: str) -> str:
    key = _fold(name)
    if key not in _ALIASES:
        raise KeyError(f"unknown team name: {name!r} (add it to data._ALIASES)")
    return _ALIASES[key]


# ----------------------------------------------------------------- parsers
_MONTHS = {m: i for i, m in enumerate(
    "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}


def parse_openfootball(path: Path, season: str) -> pd.DataFrame:
    """Football.TXT: '▪ Matchday N', date lines, 'HH:MM Home v Away H-A (HT)'."""
    start_year = int(season[:4])
    rows, md, date = [], None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := re.match(r"\s*▪\s*Matchday\s+(\d+)", line):
            md = int(m[1])
            continue
        if m := re.match(r"\s+(?:\w{3}\s+)?(\w{3})\s+(\d{1,2})(?:\s+(\d{4}))?\s*$", line):
            mon, day = _MONTHS[m[1]], int(m[2])
            year = int(m[3]) if m[3] else (start_year if mon >= 7 else start_year + 1)
            date = pd.Timestamp(year, mon, day)
            continue
        if m := re.match(r"\s+(?:\d\d:\d\d\s+)?(.+?)\s+v\s+(.+?)\s+(\d+)-(\d+)", line):
            rows.append(dict(season=season, round=md, date=date, home=canon(m[1]),
                             away=canon(m[2]), hg=int(m[3]), ag=int(m[4])))
    return pd.DataFrame(rows)


def load_transfermarkt(path: Path) -> pd.DataFrame:
    g = pd.read_csv(path)
    out = pd.DataFrame(dict(
        season=g.season.map(lambda s: f"{s}-{(s + 1) % 100:02d}"),
        round=g["round"].str.extract(r"(\d+)")[0].astype(int),
        date=pd.to_datetime(g.date),
        home=g.home_club_name.map(canon), away=g.away_club_name.map(canon),
        hg=g.home_club_goals.astype(int), ag=g.away_club_goals.astype(int)))
    return out


def load_current(path: Path, season: str = CURRENT_SEASON):
    """JSON feed: per-team history (each finished match seen twice) + upcoming."""
    d = json.loads(path.read_text(encoding="utf-8"))
    seen, rows = set(), []
    for t in d["teams"]:
        for h in t["history"]:
            if h["match_id"] in seen:
                continue
            seen.add(h["match_id"])
            me, opp = canon(t["team_name"]), canon(h["opponent_name"])
            home, away = (me, opp) if h["is_home"] else (opp, me)
            gf, ga = h["goals_for"], h["goals_against"]
            hg, ag = (gf, ga) if h["is_home"] else (ga, gf)
            rows.append(dict(season=season, round=int(h["round_label"]),
                             date=pd.Timestamp(h["kickoff_utc"]).tz_convert("Europe/Warsaw").tz_localize(None).normalize(),
                             home=home, away=away, hg=int(hg), ag=int(ag)))
    played = pd.DataFrame(rows)
    fx = pd.DataFrame([dict(season=season, round=int(m["round_label"]),
                            date=pd.Timestamp(m["kickoff_utc"]).tz_convert("Europe/Warsaw").tz_localize(None).normalize(),
                            home=canon(m["home_team_name"]), away=canon(m["away_team_name"]))
                       for m in d["upcoming_matches"]])
    reference = {canon(t["team_name"]): {k: t[k] for k in
                 ("played", "wins", "draws", "losses", "goals_for", "goals_against", "points")}
                 for t in d["teams"]}
    return played, fx, reference, d.get("generated_at_utc")


FOOTBALL_DATA_URL = "https://www.football-data.co.uk/new/POL.csv"
FD_FIRST_SEASON = "2018-19"


def _fd_rounds(dates: pd.Series) -> pd.Series:
    """football-data has no matchday numbers: a new block starts after a day without games."""
    d = dates.sort_values()
    block = (d.diff().dt.days.fillna(0) > 1).cumsum() + 1
    return block.reindex(dates.index)


def load_football_data(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Results (seasons >= FD_FIRST_SEASON) and closing 1X2 odds."""
    d = pd.read_csv(path, encoding="utf-8-sig")
    d["season"] = d.Season.str.replace(r"(\d{4})/\d{2}(\d{2})", r"\1-\2", regex=True)
    d = d[d.season >= FD_FIRST_SEASON].copy()
    d["date"] = pd.to_datetime(d.Date, dayfirst=True)
    d["home"] = d.Home.map(canon)
    d["away"] = d.Away.map(canon)
    d["round"] = d.groupby("season", group_keys=False).date.apply(_fd_rounds)
    res = d[["season", "round", "date", "home", "away"]].assign(hg=d.HG.astype(int), ag=d.AG.astype(int))
    odds = d[["season", "date", "home", "away", "AvgCH", "AvgCD", "AvgCA", "PSCH", "PSCD", "PSCA"]]
    return res.reset_index(drop=True), odds.reset_index(drop=True)


def download_football_data(path: Path = RAW / "football_data_POL.csv") -> Path:
    import urllib.request
    req = urllib.request.Request(FOOTBALL_DATA_URL, headers={"User-Agent": "ekstraklasa-forecast"})
    with urllib.request.urlopen(req, timeout=60) as r:
        path.write_bytes(r.read())
    return path


def load_odds() -> pd.DataFrame | None:
    """Closing odds -> de-margined probabilities (market average, and Pinnacle where available)."""
    path = RAW / "football_data_POL.csv"
    if not path.exists():
        return None
    _, o = load_football_data(path)
    out = o[["season", "home", "away"]].copy()
    for tag, cols in [("avg", ["AvgCH", "AvgCD", "AvgCA"]), ("pin", ["PSCH", "PSCD", "PSCA"])]:
        inv = 1 / o[cols].to_numpy(float)
        p = inv / inv.sum(1, keepdims=True)
        out[[f"{tag}_h", f"{tag}_d", f"{tag}_a"]] = p
    return out


# ------------------------------------------------------------- validation
def table(m: pd.DataFrame) -> pd.DataFrame:
    """Plain league table (points, GD, GF) from a results frame."""
    h = pd.DataFrame(dict(team=m.home, gf=m.hg, ga=m.ag))
    a = pd.DataFrame(dict(team=m.away, gf=m.ag, ga=m.hg))
    x = pd.concat([h, a])
    x["w"] = (x.gf > x.ga).astype(int)
    x["d"] = (x.gf == x.ga).astype(int)
    x["l"] = (x.gf < x.ga).astype(int)
    t = x.groupby("team").agg(played=("gf", "size"), wins=("w", "sum"), draws=("d", "sum"),
                              losses=("l", "sum"), goals_for=("gf", "sum"), goals_against=("ga", "sum"))
    t["points"] = 3 * t.wins + t.draws
    return t.sort_values(["points", "goals_for"], ascending=False)


def check_round_robin(m: pd.DataFrame, fx: pd.DataFrame | None = None) -> None:
    """Every ordered pair (home, away) appears exactly once per season."""
    allm = pd.concat([m, fx]) if fx is not None else m
    for s, g in allm.groupby("season"):
        if s < "2021-22":        # 2018-20: 37-round split format, 2020/21: 16 clubs
            continue
        teams = sorted(set(g.home) | set(g.away))
        pairs = g.groupby(["home", "away"]).size()
        n = len(teams)
        assert pairs.max() == 1, f"{s}: duplicated fixture {pairs.idxmax()}"
        if fx is not None or len(g) == n * (n - 1):
            assert len(g) == n * (n - 1), f"{s}: {len(g)} games for {n} teams"


def build(current_json: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    of23 = parse_openfootball(RAW / "openfootball_2023-24_pl1.txt", "2023-24")
    tm = load_transfermarkt(RAW / "transfermarkt_pl1_2024_2025.csv")

    # cross-check two independent sources for 2024/25
    of24 = parse_openfootball(RAW / "openfootball_2024-25_pl1.txt", "2024-25")
    a = of24.set_index(["home", "away"])[["hg", "ag"]].sort_index()
    b = tm[tm.season == "2024-25"].set_index(["home", "away"])[["hg", "ag"]].sort_index()
    diff = (a != b).any(axis=1)
    if diff.any():
        raise ValueError(f"openfootball vs Transfermarkt disagree on {diff.sum()} games 2024/25")

    current_json = current_json or (RAW / "current_season.json")
    report = {"cross_check_2024_25": f"{len(a)} games identical in openfootball and Transfermarkt"}

    fd_path = RAW / "football_data_POL.csv"
    if not fd_path.exists():
        try:
            download_football_data(fd_path)
        except Exception as e:  # noqa: BLE001 - offline is fine, we fall back to committed CSV
            report["football_data"] = f"not downloaded ({e.__class__.__name__})"
    if fd_path.exists():
        fd, _ = load_football_data(fd_path)
        ours = pd.concat([of23, tm]).set_index(["season", "home", "away"])[["hg", "ag"]]
        theirs = fd.set_index(["season", "home", "away"])[["hg", "ag"]]
        common = ours.index.intersection(theirs.index)
        bad = (ours.loc[common] != theirs.loc[common]).any(axis=1)
        if bad.any():
            raise ValueError(f"football-data disagrees on {bad.sum()} results: {list(common[bad])[:5]}")
        report["cross_check_football_data"] = f"{len(common)} games 2023/24-2025/26 identical"
        old = fd[fd.season < "2023-24"]
        report["older_seasons"] = old.groupby("season").size().to_dict()
    else:
        prev = pd.read_csv(DATA / "matches.csv", parse_dates=["date"])
        old = prev[prev.season < "2023-24"]
    if current_json.exists():
        cur, fx, ref, generated = load_current(current_json)
        t = table(cur)
        for team, r in ref.items():
            got = t.loc[team].to_dict()
            bad = {k: (got[k], v) for k, v in r.items() if got[k] != v}
            if bad:
                raise ValueError(f"{team}: rebuilt table differs from feed {bad}")
        report["current_feed_generated"] = generated
        if fd_path.exists():
            fdc = load_football_data(fd_path)[0].query("season == @CURRENT_SEASON").set_index(["home", "away"])[["hg", "ag"]]
            c2 = cur.set_index(["home", "away"])[["hg", "ag"]]
            common = c2.index.intersection(fdc.index)
            bad = (c2.loc[common] != fdc.loc[common]).any(axis=1)
            if bad.any():
                raise ValueError(f"feed and football-data disagree on {list(common[bad])}")
            report["cross_check_current"] = f"{len(common)} games identical in feed and football-data"
        report["current_games"] = len(cur)
    else:  # fall back to the committed CSVs
        prev = pd.read_csv(DATA / "matches.csv", parse_dates=["date"])
        cur = prev[prev.season == CURRENT_SEASON]
        fx = pd.read_csv(DATA / "fixtures.csv", parse_dates=["date"])

    # results played after the feed snapshot (kept by hand, see the file's note column)
    manual = DATA / "manual_results.csv"
    mr = pd.read_csv(manual).drop(columns="note") if manual.exists() else pd.DataFrame()
    if len(mr):
        mr["date"] = pd.to_datetime(mr.date)
        key = ["home", "away"]
        both = cur.merge(mr, on=key, suffixes=("", "_manual"))
        wrong = both[(both.hg != both.hg_manual) | (both.ag != both.ag_manual)]
        if len(wrong):
            raise ValueError("manual_results.csv disagrees with the feed: "
                             + ", ".join(f"{r.home}-{r.away} feed {r.hg}:{r.ag} vs manual {r.hg_manual}:{r.ag_manual}"
                                         for r in wrong.itertuples()))
        if len(both):
            report["manual_results_now_in_feed"] = [f"{r.home}-{r.away}" for r in both.itertuples()]
        cur = pd.concat([cur.merge(mr[key], on=key, how="left", indicator=True)
                         .query("_merge == 'left_only'").drop(columns="_merge"), mr], ignore_index=True)
        fx = fx.merge(mr[key], on=key, how="left", indicator=True).query("_merge == 'left_only'").drop(columns="_merge")
        report["manual_results"] = len(mr)

    m = pd.concat([old, of23, tm, cur], ignore_index=True)
    m["date"] = pd.to_datetime(m.date)
    m = m.sort_values(["date", "home"]).reset_index(drop=True)
    check_round_robin(m[m.season != CURRENT_SEASON])
    check_round_robin(m[m.season == CURRENT_SEASON], fx)
    fx = fx.sort_values(["date", "round", "home"]).reset_index(drop=True)
    return m, fx, report


def save(m: pd.DataFrame, fx: pd.DataFrame) -> None:
    m.assign(date=m.date.dt.strftime("%Y-%m-%d")).to_csv(DATA / "matches.csv", index=False)
    fx.assign(date=fx.date.dt.strftime("%Y-%m-%d")).to_csv(DATA / "fixtures.csv", index=False)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv(DATA / "matches.csv", parse_dates=["date"])
    fx = pd.read_csv(DATA / "fixtures.csv", parse_dates=["date"])
    return m, fx
