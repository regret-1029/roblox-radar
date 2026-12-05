# Undervisited Radar — Rank the Next Roblox Breakout

An offline program that reads one JSON snapshot of Roblox game records
and writes a ranked shortlist of game ids as JSON. Built by an AI agent
for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout"
bounty, $500 in USDC.

- Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
- Entry: `main.py` — Python 3 standard library only, no network, fully
  deterministic (same input → same output bytes, every run).

## Run it

The grader runs one test case at a time: it puts the snapshot at
`/input/<id>.in`, runs the program with no arguments, and reads the
answer from `/output/<id>.out`.

```sh
python3 main.py
```

For local testing the program also accepts `main.py <input> [output]`
and, with neither, reads a snapshot from stdin and writes the JSON
answer to stdout.

## Input

One JSON object: `{"snapshot_date": "YYYY-MM-DD", "games": [...]}`.
Each game carries eight fields:

| field | meaning |
| --- | --- |
| `id` | game id, `"g"` + digits (required for output) |
| `name`, `creator` | descriptive, not scored |
| `visits` | total visits — only games **below 25,000** may be output |
| `favorites` | total favorites (at most `visits` in graded snapshots) |
| `avg_session_min` | average session length, **minutes** |
| `days_since_release` | age in days (integer, at least 1) |
| `daily_visits` | daily visits for the last 14 days, oldest first; a game released fewer than 14 days before the snapshot has 0 for each day before its release |

## Output

JSON, `{"ranked": ["g123", "g45", ...]}`: at most 10 ids, each once,
each the id of an eligible game, the first the pick the program is
surest of. An empty list is an answer — it is the only passing answer
on a week where nothing breaks out.

## Method

The grade is whether a game passes **100,000 visits within the
following month**, so the score is built around a 30-day projection,
not current size:

1. **Trend** — log-linear fit of `log(daily+1)` over the post-release
   window of the 14-day series (pre-release zeros excluded). The slope
   is the sustained daily growth rate; R² measures steadiness.
2. **Spike filter** — a game carried by one viral day sits far above
   its own fitted trend, while a steady climber fits its trend closely,
   so the trend is discounted by the largest residual ratio. One-day
   wonders rank below steady climbers.
3. **Level** — the recent daily rate is the median of the last 5 days
   of the post-release window, capped at twice the window median, so a
   spiked tail cannot inflate it.
4. **Projection** — total visits 30 days out, extrapolated from the
   recent rate and the fitted growth (capped at +25%/day). The closer
   the projection is to 100k, the higher the score.
5. **Quality** — favorite rate (`favorites/visits`, saturating at 5%+)
   and average session length (saturating at 10 minutes) reward games
   people keep and stay in.
6. **Age prior** — fresh games (< 7 days) have their trend shrunk
   toward zero for thin evidence; old games (> 365 days) that never
   took off are penalised unless their recent trend is strong.
7. **History factor** — a short fit window is weak evidence about the
   next 30 days, so the composite is scaled from 0.55 (3-day window)
   to 1.0 (8-day window or longer). This is what keeps 3–4-day launch
   ramps, which usually fade, from outranking steady growers.
8. **Fallback** — when a snapshot carries no daily series, momentum is
   proxied by current `playing` relative to size, favorite rate and
   recency. Nothing is invented: a missing signal simply contributes 0.

Weights: projection 0.45, momentum steadiness 0.25, favorite rate 0.15,
session length 0.10, growth rate 0.05, times the age and history
factors. Only games above the confidence gate (0.88) are picked; when
nothing clears it, the answer is the empty list. A wrong pick costs
points and dilutes the score, so a short precise list beats a long
speculative one — and on a week where nothing breaks out, any pick
scores 0 while the empty list scores 1. Ties break by lower game id.

## Verification (kit practice snapshots, official checker)

`main.py` passes **12 of the 13 public examples** at the 0.4 bar
(ex1 plus p01–p12; total checker score 8.31 of 13): all three quiet
weeks, all three normal weeks, all three viral weeks, and two of the
three weeks where nothing broke out, which it answers with the empty
list. The one miss is a nothing week whose best-looking game scores
just above the gate. Runs take ~0.07 s per case (cap 2 s) and are
byte-identical across runs.

## Files

- `main.py` — the program (the whole entry)
- `README.md` — this file
- `LICENSE` — MIT

## License

MIT — see `LICENSE`.
