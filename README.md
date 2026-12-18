# Ekstraklasa forecast

Who wins the Polish league, who makes Europe and who goes down, as probabilities, updated after every round.

**Live page:** https://petercode-cmd.github.io/ekstraklasa-forecast/

![Forecast table](docs/img/table.png)

## Where things stand (after round 18, 18 Dec 2026)

- **Lech are clear favourites but not certain.** Two points ahead of Górnik and rated clearly stronger by the model: 72% title chance, 19% for Górnik, 5% for Legia. Nobody else is above 2%.
- **The relegation fight is three clubs for three places, with Wisła Płock as the wild card.** Wieczysta (78%), Śląsk (68%) and Radomiak (68%) are in the bottom three and the model doesn't see them as better than their position. Wisła Płock sits at 29%.
- **Wisła Płock could go down and still play in Europe.** They are in the Polish Cup quarter-finals with a home tie against a third-tier club, so the model gives them a 24% chance of a European place. The cup winner is guaranteed a European league phase in 2027/28.
- **Lower leagues have a ~18% combined shot at Europe through the cup.** Ruch Chorzów and Polonia Warszawa are about 7% each.

![Title race](docs/img/title_race.png)

## How it works

1. **Ratings.** A [Dixon-Coles](https://doi.org/10.1111/1467-9876.00065) model gives each club an attack and a defence rating, plus home advantage and a small correction for 0-0 / 1-0 / 1-1 scores. It is fitted on every Ekstraklasa game since 2018/19, with older games counting less (half-life of two years). Ratings are shrunk towards the league average, and promoted clubs start a bit below it. Without that shrinkage, three good results in August would make a newcomer look like a title contender.
2. **Simulation.** The remaining fixtures are played 50,000 times. Each simulated season draws its own set of ratings from the model's uncertainty, so the spread reflects both match luck and the fact that we don't know exactly how good each team is.
3. **Rules.** Ties are broken like the real league (head-to-head first, then goal difference). The bottom three go down. The remaining Polish Cup bracket is simulated too, because the cup winner takes a European place and pushes it down the table if they already finished in the top 4.
4. **Replay.** The forecast is re-run as it would have looked after every round, using only what was known at the time. That's where the title-race chart comes from.

## Does it actually work?

Every number below comes from replaying past seasons game by game. The model is refitted before each round, so it never sees the future. Its settings (how fast old games fade, how hard ratings are pulled to the average) are also chosen only from the seasons *before* the one being predicted. Elo gets the same treatment. That matters: tuning on the same seasons you then score made the model look better than it is (0.2159 on 2021/22–2025/26 vs the honest 0.2180 below). The edge over Elo survived the honest version.

The real benchmark is the betting market: closing odds on the same games, with the bookmaker margin removed.

| Predicting single matches (home/draw/away) | games | RPS ↓ |
|---|---|---|
| Always predict the league's base rates | 1224 | 0.2255 |
| Elo | 1224 | 0.2206 |
| **This model** | 1224 | **0.2180** |
| Closing odds, market average | 1224 | 0.2131 |
| 2026/27 so far: model / Elo / market | 162 | 0.2183 / 0.2176 / 0.2169 |

*2022/23–2025/26, each season predicted with settings tuned on the seasons before it.*

The market is better, as it should be: bookmakers see injuries, line-ups and team news, and this model only sees results. Going from base rates to the market, the model covers about 60% of the distance using nothing but scores, and it beats Elo. This season Elo is marginally ahead so far, but 162 games is too few to say much. The absolute gaps look small because Ekstraklasa is one of the least predictable leagues in Europe.

For the table forecasts, the question is whether a "30%" really happens about 30% of the time. Replaying 2021/22–2025/26 from seven points in each season gives about 11,000 (team, final position) forecasts. Up to 35%, where almost all of them sit, the predicted and actual rates agree within 1–3 points. The few forecasts in the 45–85% range came true more often than predicted (n = 75), so if anything the model is slightly too cautious near the top. I also tested whether sampling ratings from the model's uncertainty is worth it compared with plain fixed ratings. Over five seasons the difference is within noise (Brier score ±0.002).

The live forecast uses the settings that score best over all of 2021/22–2025/26 (`outputs/grid_search.csv`): a two-year half-life and fairly strong shrinkage. Week-to-week form is mostly noise in this league. The table-level checks above use those same settings, so they are slightly optimistic.

## What it doesn't know

- It doesn't use the odds themselves. Mixing market prices into the ratings would close most of the gap above. That would make a better forecast but a less interesting model, so the odds are kept as a yardstick only.
- Only results go in: no xG, injuries, transfers or coaching changes. A big January signing shows up only after a few games.
- Lower-league clubs in the cup are rated by division (about 0.3 goals worse in attack and defence per level, plus extra uncertainty). That's an assumption, not something fitted from data.
- The UEFA rules for 2027/28 (5 clubs: champion, cup winner, places 2–4) are hard-coded in `config/season.json`.

## Data

- 2018/19–2022/23 results and closing odds for every season: [football-data.co.uk](https://www.football-data.co.uk/) (downloaded on the fly, not stored in the repo)
- 2023/24: [openfootball](https://github.com/openfootball/europe) (public domain)
- 2024/25 and 2025/26: [Transfermarkt open dataset](https://github.com/dcaribou/transfermarkt-datasets) (CC0). Every overlapping season was cross-checked: openfootball, Transfermarkt and football-data agree on all 918 games of 2023/24–2025/26.
- 2026/27: a public results feed ([DavidG9031/ekstraklasa-form-tracker](https://github.com/DavidG9031/ekstraklasa-form-tracker)), rebuilt into a table and checked against the published standings. Games played after the last feed update go into `data/manual_results.csv` with a note.
- Polish Cup bracket: `config/cup.json`, updated by hand after each round.

## Run it

```bash
pip install -e .[test]
python -m ekstra all        # data -> backtest -> forecast -> docs/ and outputs/
python -m ekstra backtest --grid   # also redo the hyper-parameter search (~1 min)
pytest
```

**Updates.** A GitHub Action runs every morning. It fetches the latest results and rebuilds the data, checking every source against the others. It recomputes the backtest, forecast and site only if new games were played, so the page is current the morning after every round, midweek rounds included. If a source disagrees with the others, the run stops and nothing is published. The Polish Cup bracket (`config/cup.json`) is updated by hand after each cup round. The output files are in `outputs/`: the forecast table, the full position distribution, the replayed history, cup chances, team ratings and backtest scores.

```
src/ekstra/
  data.py       load + cross-check the sources
  model.py      Dixon-Coles with time decay, prior and Laplace uncertainty
  simulate.py   season + cup Monte Carlo (numba), tie-breakers, European places
  backtest.py   walk-forward match and table backtests, Elo baseline
  forecast.py   current forecast + round-by-round replay
  report.py     images and the static site
```
