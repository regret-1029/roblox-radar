# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

## Model (Round 3)

Direct binary logistic regression + exact Poisson-binomial DP truncation.
The program ships fixed full-fit weights (9 non-empty practice weeks,
n=1725, 68 breakouts) and never refits at run time — it only scores each
eligible game and picks the Bayes-optimal truncation `k`.

**Pipeline per game**

1. Huber-robust trend fit on `log(daily_visits + 1)`, Bayesian shrinkage
   of the slope toward the platform drift `mu_week` (median Huber slope
   over the week).
2. Damped mean-reverting 30-day projection
   `g(t) = mu_eff + (g_eff - mu_eff) * gamma^t` with `gamma = 0.95`,
   giving `V30` (no 100k cap) and `z_proj = ln(V30 / 100000)`.
3. Eleven logit features: `z_feat` (asymmetric standardisation —
   positive projections shrink by `min(sig_p, 1.6)`, negative ones are
   never forgiven for noise and always divide by `0.40`), `mu_week`,
   `f_fav`, `f_sess`, flipped age prior `f_age`, fade `f_fade`, flat
   baseline `z_flat`, adjusted fit quality `r2_adj` (2-day fits zeroed),
   spike residual `max_pos_resid`, quality-growth interaction `inter`,
   and peak-decline `drop_peak` (anti one-wave spike / pulse bursts).
4. Sigmoid probability, then exact DP over the Poisson-binomial
   distribution of breakouts below the cut to maximise expected DCG,
   with a separate empty-week prior `q_empty` (the fit used non-empty
   weeks only, so the prior is not double-counted).

**Weights** (full fit): `b0=-1.1622, b_proj=+0.7856, b_drift=+0.0639,
b_fav=+0.9169, b_sess=+0.8547, b_age=+0.4111, b_fade=+0.5019,
b_zflat=+0.2548, b_r2=+0.2298, b_maxres=-0.9760, b_inter=+0.4311,
b_droppeak=-1.0218`.

## Validation (official checker: 12/13 pass; only p04 below the 0.4 bar)

| set | score | set | score |
| --- | --- | --- | --- |
| ex1 | 1.0000 | p07 | 0.7569 |
| p01 | 0.4693 | p08 | 0.9364 |
| p02 | 0.4693 | p09 | 0.7412 |
| p03 | 0.7654 | p10 | 1.0000 |
| p04 | 0.3392 | p11 | 1.0000 |
| p05 | 0.6367 | p12 | 1.0000 |
| p06 | 0.6013 | | |

Strict 12-fold leave-one-week-out CV of this configuration: **8.7985/12,
11/12 pass the 0.4 bar, 8/12 pass 0.6** (precision 66.0%, recall 51.5%).
Two runs are byte-identical; one set takes far under the 2s cap.

## Run

Graded mode (make.fun): reads `/input/*.in`, writes `/output/<id>.out`.
Local test: `python3 main.py <snapshot.in>` prints `{"ranked": [...]}`.
Python 3 stdlib only, no network, deterministic.
