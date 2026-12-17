# Ekstraklasa forecast

Who wins the Polish league, who makes Europe and who goes down, as probabilities, updated after every round.

**Live page:** https://petercode-cmd.github.io/ekstraklasa-forecast/

![Forecast table](docs/img/table.png)

## Where things stand (after round 18, 18 Dec 2026)

- **Lech are clear favourites but not certain.** Two points ahead of Górnik and rated clearly stronger by the model: 67% title chance, 23% for Górnik, about 4% for Legia. Nobody else is above 2%.
- **The relegation fight is three clubs for three places, with Wisła Płock as the wild card.** Wieczysta (77%), Śląsk (70%) and Radomiak (67%) are in the bottom three and the model doesn't see them as better than their position. Wisła Płock sits at 28%.
- **Wisła Płock could go down and still play in Europe.** They are in the Polish Cup quarter-finals with a home tie against a third-tier club, so the model gives them a 24% chance of a European place. The cup winner is guaranteed a European league phase in 2027/28.
- **Lower leagues have a ~18% combined shot at Europe through the cup.** Ruch Chorzów and Polonia Warszawa are about 7% each.

![Title race](docs/img/title_race.png)

## How it works

1. **Ratings.** A [Dixon-Coles](https://doi.org/10.1111/1467-9876.00065) model gives each club an attack and a defence rating, plus home advantage and a small correction for 0-0 / 1-0 / 1-1 scores. It is fitted on every Ekstraklasa game since 2023/24, with older games counting less. Ratings are shrunk towards the league average, and promoted clubs start a bit below it. Without that shrinkage, three good results in August would make a newcomer look like a title contender.
2. **Simulation.** The remaining fixtures are played 50,000 times. Each simulated season draws its own set of ratings from the model's uncertainty, so the spread reflects both match luck and the fact that we don't know exactly how good each team is.
3. **Rules.** Ties are broken like the real league (head-to-head first, then goal difference). The bottom three go down. The remaining Polish Cup bracket is simulated too, because the cup winner takes a European place and pushes it down the table if they already finished in the top 4.
4. **Replay.** The forecast is re-run as it would have looked after every round, using only what was known at the time. That's where the title-race chart comes from.

## Does it actually work?

Everything below comes from replaying past seasons game by game, refitting before each round, so the model never sees the future.

| Predicting single matches (home/draw/away) | games | RPS ↓ |
|---|---|---|
| Always predict the league's base rates | 612 | 0.226 |
| Elo (tuned the same way) | 612 | 0.222 |
| **This model**, 2024/25 + 2025/26 | 612 | **0.221** |
| **This model**, 2026/27 so far (not used for tuning) | 162 | **0.219** (Elo 0.220, base rates 0.231) |

The gaps look small because Ekstraklasa is one of the least predictable leagues in Europe. Draws are common and the gap between 1st and 18th is small. The model beats both baselines, but only just beats a well-tuned Elo. Most of the benefit is in the season simulation, not in single matches.

For the table forecasts, the question is whether a "30%" really happens about 30% of the time. Replaying 2024/25 and 2025/26 from seven points in each season gives 5,000+ (team, final position) forecasts. They line up with reality well (see the reliability chart on the [live page](https://petercode-cmd.github.io/ekstraklasa-forecast/)). The 20–30% bucket happened 30% of the time against 24% predicted. That bucket has only 93 forecasts, and with just two seasons to replay it's within noise.

Hyper-parameters were picked by grid search on 2024/25 and 2025/26 (`outputs/grid_search.csv`). The data prefers long memory (half-life of about two years) and strong shrinkage. Week-to-week form is mostly noise in this league.

## What it doesn't know

- **No bookmaker benchmark yet.** Closing odds are the real test for a model like this. The usual free source (football-data.co.uk) wasn't reachable when I built this, so the comparison above is against Elo and base rates only. It's the first thing to add.
- Only results go in: no xG, injuries, transfers or coaching changes. A big January signing shows up only after a few games.
- Lower-league clubs in the cup are rated by division (about 0.3 goals worse in attack and defence per level, plus extra uncertainty). That's an assumption, not something fitted from data.
- The UEFA rules for 2027/28 (5 clubs: champion, cup winner, places 2–4) are hard-coded in `config/season.json`.

## Data

- 2023/24: [openfootball](https://github.com/openfootball/europe) (public domain)
- 2024/25 and 2025/26: [Transfermarkt open dataset](https://github.com/dcaribou/transfermarkt-datasets) (CC0). 2024/25 is in both sources and all 306 results match.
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
