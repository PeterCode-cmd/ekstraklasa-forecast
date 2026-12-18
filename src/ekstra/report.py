"""Images (social-media style table + charts) and the GitHub Pages site."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

from .data import ROOT, SHORT  # noqa: E402

DOCS = ROOT / "docs"
OUT = ROOT / "outputs"

ARROW_MIN = 0.01   # arrows only for changes of at least 1 percentage point
INK = "#1f2328"
MUTED = "#6b7280"
GRID = "#e5e7eb"
GOOD = LinearSegmentedColormap.from_list("good", ["#ffffff", "#cfe8d6", "#6fbf8a", "#1f7a46"])
BAD = LinearSegmentedColormap.from_list("bad", ["#ffffff", "#f6d0cc", "#e0736a", "#a8261f"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def pct(p: float) -> str:
    if p <= 0:
        return "–"
    if p < 0.001:
        return "<0.1%"
    if p > 0.999:
        return ">99.9%"
    return f"{100 * p:.1f}%"


def _ink_on(rgb) -> str:
    r, g, b = to_rgb(rgb)
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else INK


def table_png(res: dict, path: Path) -> None:
    t = res["table"]
    cup = res["cup"]
    in_league = set(t.team)
    outsiders = cup[~cup.team.isin(in_league)].sort_values("p_cup", ascending=False) if cup is not None else pd.DataFrame()

    cols = [("p_title", "Mistrz", GOOD, "d_p_title"), ("p_top2", "Top 2", GOOD, None),
            ("p_top4", "Top 4", GOOD, "d_p_top4"), ("p_europe", "Puchary*", GOOD, None),
            ("p_league_phase", "Faza lig.**", GOOD, None), ("p_relegation", "Spadek", BAD, "d_p_relegation")]
    n = len(t) + (len(outsiders) + 1 if len(outsiders) else 0)
    row_h = 0.36
    fig_h = 1.55 + row_h * (n + 1) + 0.55
    fig = plt.figure(figsize=(11.2, fig_h), dpi=160)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 11.2)
    ax.set_ylim(fig_h, 0)
    ax.axis("off")

    ax.text(0.35, 0.55, f"Ekstraklasa {res['season'].replace('-', '/')}: prognoza po {res['last_round']}. kolejce",
            fontsize=17, fontweight="bold", color=INK, va="center")
    ax.text(0.35, 0.98, f"{res['n_sims']:,} symulacji reszty sezonu · model Dixona-Colesa · stan na {res['asof']}"
            .replace(",", " "), fontsize=10, color=MUTED, va="center")

    x_pos, x_team, x_pts, x_xp = 0.5, 0.85, 4.05, 4.75
    x0, w = 5.3, 0.9
    y = 1.5
    hdr = dict(fontsize=9, color=MUTED, fontweight="bold", va="center")
    ax.text(x_pos, y, "#", ha="center", **hdr)
    ax.text(x_team, y, "Klub", ha="left", **hdr)
    ax.text(x_pts, y, "Pkt", ha="center", **hdr)
    ax.text(x_xp, y, "xPkt", ha="center", **hdr)
    for k, (_, name, _, _) in enumerate(cols):
        ax.text(x0 + k * w + w / 2, y, name, ha="center", **hdr)
    y += row_h * 0.75

    def cell(k, yy, p, cmap, delta=None):
        v = min(p, 1.0) ** 0.6 if p > 0 else 0
        c = cmap(0.08 + 0.92 * v) if p > 0 else (1, 1, 1, 1)
        ax.add_patch(plt.Rectangle((x0 + k * w + 0.03, yy - row_h / 2 + 0.03), w - 0.06, row_h - 0.06,
                                   facecolor=c, edgecolor="none"))
        ink = _ink_on(c[:3])
        ax.text(x0 + k * w + w / 2 - (0.12 if delta is not None and abs(delta) >= ARROW_MIN else 0), yy, pct(p),
                ha="center", va="center", fontsize=9.2, color=ink)
        if delta is not None and abs(delta) >= ARROW_MIN:
            up = delta > 0
            ax.text(x0 + (k + 1) * w - 0.1, yy, "▲" if up else "▼", ha="right", va="center", fontsize=6.5,
                    color=ink if p > 0.35 else ("#1f7a46" if up != (cmap is BAD) else "#a8261f"))

    for i, r in t.reset_index(drop=True).iterrows():
        if i in (4, len(t) - 3):
            ax.plot([0.35, 10.75], [y - row_h / 2, y - row_h / 2], color=MUTED, lw=0.8, ls=(0, (2, 2)))
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0.35, y - row_h / 2), 10.4, row_h, facecolor="#f6f7f9", edgecolor="none", zorder=-1))
        ax.text(x_pos, y, str(i + 1), ha="center", va="center", color=MUTED)
        ax.text(x_team, y, r.team, ha="left", va="center", color=INK, fontweight="bold" if i < 1 else None)
        ax.text(x_pts, y, f"{int(r.pts_now)}", ha="center", va="center", color=INK)
        ax.text(x_xp, y, f"{r.xpts:.1f}", ha="center", va="center", color=INK)
        for k, (col, _, cmap, dcol) in enumerate(cols):
            cell(k, y, r[col], cmap, r[dcol] if dcol else None)
        y += row_h

    if len(outsiders):
        y += 0.1
        ax.text(x_team, y, "Spoza Ekstraklasy, szansa na puchary przez Puchar Polski", fontsize=9,
                color=MUTED, va="center", style="italic")
        y += row_h
        for _, r in outsiders.iterrows():
            ax.text(x_team, y, r.team, ha="left", va="center", color=INK)
            cell(3, y, r.p_cup, GOOD)
            cell(4, y, r.p_cup, GOOD)
            y += row_h

    y += 0.15
    ax.text(0.35, y, "▲▼ zmiana o co najmniej 1 pkt proc. względem prognozy po poprzedniej kolejce.  * Mistrz, zdobywca Pucharu Polski i miejsca 2–4 "
            "(5. miejsce, jeśli zdobywca PP jest w top 4).", fontsize=7.6, color=MUTED, va="center")
    ax.text(0.35, y + 0.24, "** Mistrz lub zdobywca Pucharu Polski: gwarantowana faza ligowa (Polska 12. w rankingu UEFA).  "
            "github.com/PeterCode-cmd/ekstraklasa-forecast", fontsize=7.6, color=MUTED, va="center")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _spread(ys, gap):
    """Nudge label positions apart so they do not overlap."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def race_png(hist: pd.DataFrame, col: str, title: str, path: Path, top: int = 5) -> None:
    piv = hist.pivot(index="after_round", columns="team", values=col)
    last = piv.iloc[-1].sort_values(ascending=False)
    leaders = [t for t in last.index[:top] if last[t] >= 0.02] or list(last.index[:2])
    palette = ["#2a6ebb", "#e07b2a", "#3a9a5b", "#c23b3b", "#8a5cb8", "#7a7a7a"]
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    for t in piv.columns:
        if t not in leaders:
            ax.plot(piv.index, piv[t], color="#d6d9de", lw=1, zorder=1)
    ys = _spread([piv[t].iloc[-1] for t in leaders], 0.045)
    for k, t in enumerate(leaders):
        ax.plot(piv.index, piv[t], color=palette[k], lw=2.2, zorder=3)
        ax.text(piv.index[-1] + 0.3, ys[k], f"{SHORT.get(t, t)} {100 * piv[t].iloc[-1]:.0f}%",
                color=palette[k], va="center", fontsize=9, fontweight="bold")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.set_xlim(0, piv.index[-1] + 3.2)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("po kolejce")
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def reliability_png(rel: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=150)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax.scatter(rel.pred, rel.freq, s=np.sqrt(rel.n) * 6, color="#2a6ebb", zorder=3, edgecolor="white")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("how often it happened")
    ax.set_title("Final-position forecasts,\n2021/22–2025/26 replayed", loc="left", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _r(x, nd=4):
    if isinstance(x, float):
        return round(x, nd)
    return x


def site(res: dict, backtest: dict, path: Path) -> None:
    t = res["table"]
    payload = dict(
        season=res["season"], asof=res["asof"], last_round=res["last_round"], n_sims=res["n_sims"],
        played=res["played"], remaining=res["remaining"],
        table=[{k: _r(v) for k, v in r.items()} for r in t.to_dict("records")],
        positions={tm: [round(float(v), 4) for v in row] for tm, row in res["positions"].loc[list(t.team)].iterrows()},
        cup=[{k: _r(v) for k, v in r.items()} for r in res["cup"].to_dict("records")] if res["cup"] is not None else [],
        history=[{k: _r(v) for k, v in r.items()} for r in res["history"].to_dict("records")],
        ratings=[{k: _r(v) for k, v in r.items()} for r in res["ratings"].to_dict("records")],
        backtest=backtest,
    )
    html = (ROOT / "src" / "ekstra" / "templates" / "index.html").read_text(encoding="utf-8")
    html = html.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    path.write_text(html, encoding="utf-8")


def write_all(res: dict, backtest: dict) -> None:
    (DOCS / "img").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    table_png(res, DOCS / "img" / "table.png")
    race_png(res["history"], "p_title", "Szanse na mistrzostwo po każdej kolejce", DOCS / "img" / "title_race.png")
    race_png(res["history"], "p_relegation", "Szanse na spadek po każdej kolejce", DOCS / "img" / "relegation.png")
    reliability_png(pd.DataFrame(backtest["reliability"]), DOCS / "img" / "reliability.png")
    site(res, backtest, DOCS / "index.html")
    t = res["table"].copy()
    num = t.select_dtypes("number").columns
    t[num] = t[num].round(4)
    t.to_csv(OUT / "forecast.csv", index=False)
    res["positions"].round(4).to_csv(OUT / "position_probabilities.csv")
    res["history"].round(4).to_csv(OUT / "history.csv", index=False)
    if res["cup"] is not None:
        res["cup"].round(4).to_csv(OUT / "cup.csv", index=False)
    res["ratings"].round(4).to_csv(OUT / "ratings.csv", index=False)
    (OUT / "backtest.json").write_text(json.dumps(backtest, indent=1, ensure_ascii=False), encoding="utf-8")
