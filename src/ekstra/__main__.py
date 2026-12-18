"""python -m ekstra [data|backtest|forecast|all]"""
from __future__ import annotations

import json
import sys
import warnings

import pandas as pd

from . import backtest as B
from . import data, forecast, report
from .model import Params

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def cmd_data():
    m, fx, rep = data.build()
    data.save(m, fx)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


def cmd_backtest(grid: bool = False):
    m, _ = data.load()
    cfg, _ = forecast.load_config()
    p = Params(**cfg["model"])
    out = {"params": cfg["model"]}
    report.OUT.mkdir(exist_ok=True)
    if grid:
        g = B.grid_search(m, B.MODEL_GRID)
        g.round(5).to_csv(report.OUT / "grid_search.csv", index=False)
        print(g.head(10).to_string())
    r4 = lambda d: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
    cur = f"{cfg['season'][:4]}/{cfg['season'][5:]} so far"
    odds = data.load_odds()

    # 1) headline: every past season predicted with settings tuned only on earlier seasons
    roll = B.rolling_tuning(m, odds)
    out["rolling"] = roll
    rows = [dict(sample=f"{roll['seasons']}", **r) for r in roll["scores"]]

    # 2) the current season, never used for tuning
    oos = B.match_backtest(m, p, seasons=[cfg["season"]])
    rows.append(dict(model="Dixon-Coles (this repo)", sample=cur, **B.score(oos)))
    for r in B.baselines(m, seasons=[cfg["season"]]).itertuples():
        rows.append(dict(model=r.model, sample=cur, rps=r.rps, logloss=r.logloss, n=r.n))
    if odds is not None:
        x = oos.merge(odds, on=["season", "home", "away"])
        if len(x):
            rows.append(dict(model="Closing odds (market average)", sample=cur,
                             **B.score(x.assign(ph=x.avg_h, pd=x.avg_d, pa=x.avg_a))))

    # 3) in-sample, with the final settings (tuned on these same seasons), kept for reference
    bt = B.match_backtest(m, p)
    out["in_sample"] = dict(model=r4(B.score(bt)),
                            vs_market=[r4(r) for r in B.bookmakers(bt, odds)] if odds is not None else [])
    out["match_level"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]

    tb = B.table_backtest(m, p)
    tb_flat = B.table_backtest(m, p, uncertainty=False)
    sc = B.table_scores(tb).round(4)
    sc_flat = B.table_scores(tb_flat).round(4)
    out["table_level"] = sc.reset_index().to_dict("records")
    out["table_level_no_param_uncertainty"] = sc_flat.reset_index().to_dict("records")
    out["reliability"] = B.reliability(tb).round(4).to_dict("records")
    report.OUT.mkdir(exist_ok=True)
    (report.OUT / "backtest.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(sc)
    print(json.dumps(out["rolling"]["picked"], indent=1))


def cmd_forecast():
    res = forecast.run()
    bt = json.loads((report.OUT / "backtest.json").read_text(encoding="utf-8"))
    report.write_all(res, bt)
    t = res["table"][["team", "pts_now", "xpts", "p_title", "p_top4", "p_europe", "p_relegation"]]
    print(t.round(3).to_string(index=False))


def main(argv=None):
    argv = argv or sys.argv[1:] or ["all"]
    cmd = argv[0]
    if cmd == "data":
        cmd_data()
    elif cmd == "backtest":
        cmd_backtest(grid="--grid" in argv)
    elif cmd == "forecast":
        cmd_forecast()
    elif cmd == "all":
        cmd_data()
        cmd_backtest(grid="--grid" in argv)
        cmd_forecast()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
