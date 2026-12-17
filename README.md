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

Everything below comes from replaying five seasons (2021/22–2025/26) game by game, refitting before each round, so the model never sees the future. The real benchmark is the betting market: closing odds on the same games, with the bookmaker margin removed.

| Predicting single matches (home/draw/away) | games | RPS ↓ |
|---|---|---|
| Always predict the league's base rates | 1530 | 0.2254 |
| Elo (tuned the same way) | 1530 | 0.2185 |
| **This model** | 1530 | **0.2159** |
| Closing odds, market average | 1530 | 0.2116 |
| Closing odds, Pinnacle (on the 1336 games with Pinnacle prices) | 1336 | 0.2096 (model 0.2147) |
| 2026/27 so far (never used for tuning): model / Elo / market | 160 | 0.2190 / 0.2176 / 0.2169 |

The market is better, as it should be: bookmakers see injuries, line-ups and team news, and this model only sees results. Going from base rates to the market, the model covers about two thirds of the distance using nothing but scores. Over five seasons it clearly beats Elo. This season Elo is marginally ahead so far, but 160 games is too few to say much. The absolute gaps look small because Ekstraklasa is one of the least predictable leagues in Europe.

For the table forecasts, the question is whether a "30%" really happens about 30% of the time. Replaying the five seasons from seven points in each gives about 11,000 (team, final position) forecasts. Up to 35%, where almost all of them sit, the predicted and actual rates agree within 1–3 points. The few forecasts in the 45–85% range came true more often than predicted (n = 75), so if anything the model is slightly too cautious near the top. I also tested whether sampling ratings from the model's uncertainty is worth it compared with plain fixed ratings. Over five seasons the difference is within noise (Brier score ±0.002).

Hyper-parameters were picked by grid search on 2021/22–2025/26 (`outputs/grid_search.csv`). The data prefers long memory (half-life of about two years) and fairly strong shrinkage. Week-to-week form is mostly noise in this league.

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

A GitHub Action refreshes everything weekly during the season. The output files are in `outputs/`: the forecast table, the full position distribution, the replayed history, cup chances, team ratings and backtest scores.

```
src/ekstra/
  data.py       load + cross-check the sources
  model.py      Dixon-Coles with time decay, prior and Laplace uncertainty
  simulate.py   season + cup Monte Carlo (numba), tie-breakers, European places
  backtest.py   walk-forward match and table backtests, Elo baseline
  forecast.py   current forecast + round-by-round replay
  report.py     images and the static site
```
