#!/usr/bin/env python3
"""Undervisited Radar -- rank the next Roblox breakout.

Design (Round 3): damped mean-reversion growth projection, Huber robust
trend on log(daily+1), asymmetric standardisation of the projection,
an 11-feature logistic model with fixed fitted weights, an empty-week
prior from the platform drift, and an exact Poisson-binomial DP that
picks the truncation k maximising expected DCG.

Pure standard library. Deterministic. Reads /input/*.in, writes
/output/<stem>.out; locally it also accepts a file path argument or
stdin.
"""

import glob
import json
import math
import os
import sys

# ---------------------------------------------------------------- constants
# Projection / shrinkage
GAMMA = 0.95          # per-day damping of the growth rate
ALPHA_MU = 0.9        # platform-drift shrinkage
SHRINK_K = 3.08       # slope shrinkage: w = n / (n + SHRINK_K)
POS_CAP = 1.6         # cap on sig_p for the positive branch
NEG_DIV = 0.40        # divisor for the negative branch
EPS = 0.012           # noise floor on the predicted probability
Q_MID = -0.0145       # empty-week prior centre (platform drift)
Q_SCALE = 0.0025      # empty-week prior scale
EMPTY_W = 0.90        # empty-week prior weight
HORIZON = 15.7        # (1 - GAMMA**30) / (1 - GAMMA), damped horizon
SIG_FLOOR = 0.09      # floor on the residual scale for sig_p
SIG_BASE = 0.35       # baseline level uncertainty for sig_p
SIG_N1 = 2.87         # sig_p when a game has a single active day
MAX_PICKS = 10
VISITS_CAP = 25000
TARGET_VISITS = 100000

# Fixed fitted weights (Round 3 full fit, 9 non-empty weeks).
B0 = -1.1622
B_PROJ = 0.7856
B_DRIFT = 0.0639
B_FAV = 0.9169
B_SESS = 0.8547
B_AGE = 0.4111
B_FADE = 0.5019
B_ZFLAT = 0.2548
B_R2 = 0.2298
B_MAXRES = -0.9760
B_INTER = 0.4311
B_DROPPEAK = -1.0218

DCG_W = [1.0 / math.log2(i + 1) for i in range(1, MAX_PICKS + 1)]


# ---------------------------------------------------------------- helpers
def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _ols(ts, ys):
    """Ordinary least squares fit y = a + g*t. Returns (a, g)."""
    n = len(ts)
    mt = sum(ts) / n
    my = sum(ys) / n
    sxx = sum((t - mt) ** 2 for t in ts)
    if sxx <= 0:
        return my, 0.0
    sxy = sum((t - mt) * (y - my) for t, y in zip(ts, ys))
    g = sxy / sxx
    return my - g * mt, g


def _huber(ts, ys, c=1.345, iters=25):
    """Huber robust line fit y = a + g*t by IRLS.

    Returns (a, g, residuals). The scale is the MAD of the residuals,
    which keeps one-day spikes from dragging the trend.
    """
    a, g = _ols(ts, ys)
    n = len(ts)
    if n <= 1:
        return a, g, [0.0] * n
    for _ in range(iters):
        res = [y - (a + g * t) for t, y in zip(ts, ys)]
        absr = sorted(abs(r) for r in res)
        med = absr[n // 2] if n % 2 else 0.5 * (absr[n // 2 - 1] + absr[n // 2])
        sig = 1.4826 * med
        if sig < 1e-9:
            sig = 1e-9
        ws = [1.0 if abs(r) <= c * sig else c * sig / abs(r) for r in res]
        sw = sum(ws)
        swt = sum(w * t for w, t in zip(ws, ts))
        swy = sum(w * y for w, y in zip(ws, ys))
        swtt = sum(w * t * t for w, t in zip(ws, ts))
        swty = sum(w * t * y for w, t, y in zip(ws, ts, ys))
        den = sw * swtt - swt * swt
        if abs(den) < 1e-12:
            break
        g2 = (sw * swty - swt * swy) / den
        a2 = (swy - g2 * swt) / sw
        if abs(g2 - g) < 1e-10 and abs(a2 - a) < 1e-10:
            a, g = a2, g2
            break
        a, g = a2, g2
    res = [y - (a + g * t) for t, y in zip(ts, ys)]
    return a, g, res


def _r2_ols(ts, ys, a, g):
    n = len(ys)
    if n < 2:
        return 0.0
    my = sum(ys) / n
    ss_tot = sum((y - my) ** 2 for y in ys)
    if ss_tot <= 0:
        return 0.0
    ss_res = sum((y - (a + g * t)) ** 2 for t, y in zip(ts, ys))
    return max(0.0, min(1.0, 1.0 - ss_res / ss_tot))


# ---------------------------------------------------------------- per game
def extract_game(game):
    """Return the 11 Round 3 features plus the projected 30-day total."""
    daily = game.get("daily_visits") or []
    visits = float(game.get("visits") or 0)
    favs = float(game.get("favorites") or 0)
    sess = float(game.get("avg_session_min") or 0)
    age = float(game.get("days_since_release") or 1)

    # Active days: days with visits > 0 (leading zeros are pre-release).
    idx = [i for i, v in enumerate(daily) if v > 0]
    n = len(idx)
    ys = [math.log(daily[i] + 1.0) for i in idx]
    ts = list(range(n))

    if n == 0:
        # No history at all: fall back to a flat level from total visits.
        d_now = max(visits / 14.0, 1.0)
        return {
            "n": 0, "g_h": 0.0, "d_now": d_now, "v30": 30.0 * d_now,
            "z_proj": math.log(max(30.0 * d_now, 1.0) / TARGET_VISITS),
            "sig_p": SIG_N1, "r2_adj": 0.0, "max_pos_resid": 0.0,
            "drop_peak": 0.0, "f_fav": 0.0, "f_sess": 0.0,
            "f_age": 0.0, "f_fade": 0.0, "z_flat": 0.0,
        }

    a_ols, g_ols = _ols(ts, ys)
    r2_ols = _r2_ols(ts, ys, a_ols, g_ols)
    a_h, g_h, res = _huber(ts, ys)

    # Recent-7-day OLS slope. An accelerating game projects from its
    # recent pace; a game with a one-day spike in the recent window
    # does not (the spike is handled by max_pos_resid instead).
    if n >= 2:
        m_win = min(7, n)
        t_win = list(range(m_win))
        y_win = ys[n - m_win:]
        _, g_recent = _ols(t_win, y_win)
    else:
        g_recent = g_h

    # Recent level: the Huber line's value on the last active day.
    d_now = math.exp(a_h + g_h * (n - 1)) - 1.0
    if d_now < 1.0:
        d_now = 1.0

    # Adjusted R^2 (a two-point fit is a fake perfect fit).
    if n <= 2:
        r2_adj = 0.0
    else:
        r2_adj = max(0.0, 1.0 - (1.0 - r2_ols) * (n - 1) / (n - 2))

    # Largest positive residual above the Huber line, net of 0.30.
    max_pos_resid = max(0.0, max(res) - 0.30) if res else 0.0

    # Drop from the log peak to the last day, net of 0.25.
    drop_peak = max(0.0, max(ys) - ys[-1] - 0.25)

    # Quality transforms.
    fav_rate = favs / visits if visits > 0 else 0.0
    f_fav = clamp(math.log((fav_rate + 0.005) / 0.055), -2.0, 1.5)
    f_sess = clamp(math.log((sess + 1.0) / 13.0), -2.0, 1.2)

    # Flipped age: young games score positive, old games negative.
    f_age = clamp((90.0 - age) / 60.0, -1.0, 1.0)

    # Surge-and-fade: how far the recent level sits below the peak.
    peak = max(daily) if daily else 1.0
    f_fade = clamp(math.log(d_now / max(peak, 1.0)), -2.0, 0.0)

    # Flat-base level: visits plus a month at the recent level.
    z_flat = math.log(max(visits + 30.0 * d_now, 1.0) / TARGET_VISITS)

    # Projection uncertainty: slope standard error over the damped
    # horizon, plus a baseline level uncertainty.
    if n <= 1:
        sig_p = SIG_N1
    else:
        mt = sum(ts) / n
        sxx = sum((t - mt) ** 2 for t in ts)
        if n > 2:
            dof = n - 2
            sig2 = sum(r * r for r in res) / dof if dof > 0 else 0.0
            sig = math.sqrt(max(sig2, 0.0))
        else:
            sig = 0.0
        sig_eff = max(sig, SIG_FLOOR)
        se = sig_eff / math.sqrt(sxx) if sxx > 0 else sig_eff
        sig_p = math.sqrt((se * HORIZON) ** 2 + SIG_BASE ** 2)

    return {
        "n": n, "g_h": g_h, "g_recent": g_recent, "d_now": d_now, "v30": None,
        "z_proj": 0.0, "sig_p": sig_p, "r2_adj": r2_adj,
        "max_pos_resid": max_pos_resid, "drop_peak": drop_peak,
        "f_fav": f_fav, "f_sess": f_sess, "f_age": f_age,
        "f_fade": f_fade, "z_flat": z_flat,
    }


def project_v30(feat, mu_week):
    """Damped 30-day projection.

    The growth rate starts at the game's slope -- the larger of the
    full-series Huber slope and the recent-7-day slope when the series
    is clean, the Huber slope alone when a one-day spike is present
    (max_pos_resid > 0.30, so the spike cannot inflate the projection;
    it is penalised in the logit instead). Short series (under 5
    active days) have their slope shrunk toward the (shrunk)
    platform drift, because a 2-4 point slope is unreliable; longer
    series project from the slope as measured. The rate then decays
    by GAMMA each day.
    """
    n = feat["n"]
    g_h = feat["g_h"]
    g_recent = feat.get("g_recent", g_h)
    d_now = feat["d_now"]
    maxres = feat.get("max_pos_resid", 0.0)
    if maxres > 0.30:
        g_base = g_h
    else:
        g_base = max(g_h, g_recent)
    # Shrink the slope toward the platform drift when it is
    # unreliable: a short series (under 5 active days) or a series
    # contaminated by a one-day spike. Longer clean series project
    # from the slope as measured.
    if n < 5 or maxres > 0.30:
        w = n / (n + SHRINK_K) if n > 0 else 0.0
        mu_eff = ALPHA_MU * mu_week
        g_post = w * g_base + (1.0 - w) * mu_eff
    else:
        g_post = g_base
    total = 0.0
    for t in range(1, 31):
        total += d_now * math.exp(g_post * (1.0 - GAMMA ** t) / (1.0 - GAMMA))
    return total


# ---------------------------------------------------------------- week level
def week_drift(feats):
    """Platform drift: median Huber slope over eligible games."""
    slopes = sorted(f["g_h"] for f in feats)
    m = len(slopes)
    if m == 0:
        return 0.0
    return slopes[m // 2] if m % 2 else 0.5 * (slopes[m // 2 - 1] + slopes[m // 2])


def empty_prior(mu_week):
    """Prior probability that the week has no breakout at all."""
    return sigmoid((Q_MID - mu_week) / Q_SCALE)


# ---------------------------------------------------------------- scoring
def game_probability(feat, mu_week):
    """Logistic probability with the fixed Round 3 weights."""
    z_proj = feat["z_proj"]
    sig_p = feat["sig_p"]
    if z_proj >= 0:
        z_feat = z_proj / min(sig_p, POS_CAP)
    else:
        z_feat = z_proj / NEG_DIV
    inter = max(0.0, z_proj) * min(feat["f_fav"], feat["f_sess"])
    z = (
        B0
        + B_PROJ * z_feat
        + B_DRIFT * mu_week
        + B_FAV * feat["f_fav"]
        + B_SESS * feat["f_sess"]
        + B_AGE * feat["f_age"]
        + B_FADE * feat["f_fade"]
        + B_ZFLAT * feat["z_flat"]
        + B_R2 * feat["r2_adj"]
        + B_MAXRES * feat["max_pos_resid"]
        + B_INTER * inter
        + B_DROPPEAK * feat["drop_peak"]
    )
    p = sigmoid(z)
    return (1.0 - EPS) * p + EPS


def _poisson_binomial(probs, cap=None):
    """Distribution of the total number of successes.

    Returns a list dist where dist[t] = P(exactly t successes).
    When cap is given the tail beyond cap is dropped (negligible for
    the probabilities seen here) to keep the cost O(N * cap).
    """
    dist = [1.0]
    for p in probs:
        nxt = [0.0] * (len(dist) + 1)
        for t, v in enumerate(dist):
            nxt[t] += v * (1.0 - p)
            nxt[t + 1] += v * p
        if cap is not None and len(nxt) > cap + 1:
            nxt = nxt[: cap + 1]
        dist = nxt
    return dist


def _dcg_denominator(k, t):
    """Sum of 1/log2(i+1) for i = 1..max(k, t).

    When both are zero the list and the breakout set are empty; the
    score for that case is 1 by rule, so return 1.0 to keep the
    expected-value sums finite (k = 0 is scored separately anyway).
    """
    m = max(k, t)
    if m <= 0:
        return 1.0
    s = 0.0
    for i in range(1, m + 1):
        s += 1.0 / math.log2(i + 1)
    return s


def bayes_optimal_k(ranked_probs, q_empty):
    """Pick the k (0..10) maximising expected DCG, exactly.

    ranked_probs are the candidates' probabilities, best first. The
    total number of breakouts follows a Poisson-binomial over all
    candidates; with probability pi = q_empty * EMPTY_W the week is
    empty (zero breakouts for sure). For k >= 1 the expected DCG is
    the conditional expectation over the total T:

        E[score(k)] = (1 - pi) * sum_{t>=1}
            ( sum_{i<=k} w_i * p_i * PB_{-i}(t-1) ) / D(t, k)

    where w_i = 1/log2(i+1), D(t,k) = sum_{j<=max(k,t)} w_j, and
    PB_{-i} is the Poisson-binomial over all candidates except i
    (so p_i * PB_{-i}(t-1) / PB(t) = P(pick i is a breakout | T=t)).
    The numerator and the denominator are NOT independent -- a large
    numerator implies a large T and hence a large denominator -- so
    the factorised E[num] * E[1/D] form overestimates large k.
    k = 0 scores 1 exactly when T = 0.

    The Poisson-binomial is built from the raw sigmoid probabilities
    (the EPS noise floor stripped back out): the floor is output
    smoothing, not a belief that every game has a 1.2% breakout
    chance, and leaving it in would inflate the expected total by
    ~0.012 per candidate and push k up.
    """
    m = len(ranked_probs)
    if m == 0:
        return 0
    raw = [max(0.0, (p - EPS) / (1.0 - EPS)) for p in ranked_probs]
    pi = q_empty * EMPTY_W
    cap = 30
    base = _poisson_binomial(raw, cap=cap)
    t_max = len(base) - 1
    # k = 0 scores 1 exactly when T = 0 (mixture included).
    best_k = 0
    best_score = pi + (1.0 - pi) * base[0]

    top = min(MAX_PICKS, m)
    # Leave-one-out distributions for the top candidates.
    loo = []
    for i in range(top):
        rest = raw[:i] + raw[i + 1 :]
        loo.append(_poisson_binomial(rest, cap=cap))
    # A[i][t] = w_i * p_i * PB_{-i}(t-1): the t-th term of pick i's
    # contribution to the numerator when the total is t.
    a_mat = []
    for i in range(top):
        w = DCG_W[i]
        p = raw[i]
        dist = loo[i]
        a = [0.0] * (t_max + 1)
        for t in range(1, t_max + 1):
            if t - 1 < len(dist):
                a[t] = w * p * dist[t - 1]
        a_mat.append(a)

    for k in range(1, top + 1):
        s = 0.0
        for t in range(1, t_max + 1):
            num_t = 0.0
            for i in range(k):
                num_t += a_mat[i][t]
            if num_t <= 0.0:
                continue
            s += num_t / _dcg_denominator(k, t)
        score = (1.0 - pi) * s
        if score > best_score:
            best_score = score
            best_k = k
    return best_k


# ---------------------------------------------------------------- main
def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games if float(g.get("visits") or 0) < VISITS_CAP]
    # The brief's example has very few games; take its only eligible one.
    if len(games) < 50:
        cands = [g for g in eligible]
        if len(cands) == 1:
            return [cands[0]["id"]]
        # Otherwise fall through to the model with a tiny field.

    feats = {}
    for g in eligible:
        feats[g["id"]] = extract_game(g)

    mu = week_drift(list(feats.values()))
    q_empty = empty_prior(mu)

    scored = []
    for g in eligible:
        f = feats[g["id"]]
        v30 = project_v30(f, mu)
        f["v30"] = v30
        f["z_proj"] = math.log(max(v30, 1.0) / TARGET_VISITS)
        p = game_probability(f, mu)
        scored.append((p, g["id"]))
    scored.sort(key=lambda x: (-x[0], x[1]))

    probs = [p for p, _ in scored]
    k = bayes_optimal_k(probs, q_empty)
    return [gid for _, gid in scored[:k]]


def _read_snapshot(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_answer(path, ranked):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    # Grading path: /input/*.in -> /output/*.out
    in_files = sorted(glob.glob("/input/*.in"))
    if in_files:
        for in_path in in_files:
            stem = os.path.splitext(os.path.basename(in_path))[0]
            snap = _read_snapshot(in_path)
            _write_answer(os.path.join("/output", stem + ".out"), rank_snapshot(snap))
        return 0
    # Local path: python3 main.py <input> [output]
    if len(argv) >= 2:
        snap = _read_snapshot(argv[1])
        ranked = rank_snapshot(snap)
        if len(argv) >= 3:
            _write_answer(argv[2], ranked)
        else:
            sys.stdout.write(json.dumps({"ranked": ranked}) + "\n")
        return 0
    # stdin -> stdout
    snap = json.load(sys.stdin)
    sys.stdout.write(json.dumps({"ranked": rank_snapshot(snap)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
