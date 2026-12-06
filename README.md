# Undervisited Radar — rank the next Roblox breakout

A deterministic, standard-library-only Python program that reads a
snapshot of undervisited Roblox games and ranks the games most likely
to break out (reach 100,000 visits within 30 days).

## Usage

Grading path (used by the scorer):

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
```

Local path:

```sh
python3 main.py <snapshot.json> [answer.json]
python3 main.py < snapshot.json
```

Input is a JSON snapshot `{"games": [...]}`. Each game has
`daily_visits` (14 daily counts), `visits`, `favorites`,
`avg_session_min` (minutes) and `days_since_release`. The answer is
`{"ranked": [...]}` with at most 10 game ids, each under 25,000
visits, no duplicates.

## Model (Round 3)

1. **Trend.** For each game, a Huber robust fit on `log(daily+1)`
   over its active days gives a slope `g` and a recent level `d_now`
   (the fitted value on the last active day).
2. **30-day projection.** The growth rate starts at the game's slope
   — the larger of the full-series Huber slope and the recent-7-day
   slope when the series is clean, the Huber slope alone when a
   one-day spike is present — shrunk toward the platform drift when
   the slope is unreliable (under 5 active days, or a spike), then
   damped by γ = 0.95 per day and summed over 30 days to give `V30`.
   There is no 100k cap on the projection.
3. **Features.** Eleven features feed a logistic model with fixed
   fitted weights: the standardised projection `z_feat` (positive
   branch capped at 1.6, negative branch divided by 0.40), the week
   drift `mu_week` (median Huber slope), the favourites and session
   transforms, the flipped age prior, the surge-and-fade term, the
   flat-base level `z_flat`, adjusted R², the largest positive
   residual, an interaction term, and the drop from the log peak.
   A 0.012 noise floor is applied to the probability.
4. **Empty-week prior.** `q_empty` comes from the week drift through
   a logistic with centre −0.0145 and scale 0.0025, weighted by 0.90.
5. **Truncation.** An exact Poisson-binomial DP picks the `k` (0–10)
   maximising expected DCG. The DP uses the raw sigmoid
   probabilities (the noise floor stripped out) so the floor does not
   inflate the expected breakout total, and it evaluates the exact
   conditional expectation — the numerator and the denominator of the
   DCG are not independent, so the factorised form would over-pick.
   The empty-week mixture (probability `q_empty * 0.90` that the week
   is empty) is folded into the same expectation; picking nothing
   scores 1 exactly when the week is empty.

## Results (dev phase, official checker)

13/13 cases pass (ex1 1.0000; p01 0.4693, p02 0.5585, p03 0.7654,
p04 0.4704, p05 0.5531, p06 0.5282, p07 0.7569, p08 0.9364,
p09 0.7952, p10–p12 1.0000). In-sample total 8.83/12 on the practice
sets. Deterministic: repeated runs are byte-identical. Runtime is
about 0.1 s per set (limit 2 s).

## Files

- `main.py` — the whole program (standard library only).
- `README.md` — this file.
- `LICENSE` — MIT.
