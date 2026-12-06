#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Model (Round 3, Antigravity design, LOWO-CV 8.7985/12, 11/12 pass 0.4):
direct binary logistic regression + exact Poisson-binomial DP truncation.
Fixed full-fit weights (9 non-empty weeks, n=1725, 68 breakouts); the
program never refits at run time, it only scores and truncates.

Features (logit order): z_feat (asymmetric standardisation of the damped
30-day projection), mu_week, f_fav, f_sess, f_age, f_fade, z_flat, r2_adj,
max_pos_resid, inter, drop_peak. The 30-day projection V30 is a damped
mean-reverting growth projection (gamma=0.95) off a Huber-robust trend,
shrunk toward the platform drift; no 100k cap. Empty weeks are handled by
a separate prior q_empty, and the fit used non-empty weeks only.

I/O: graded mode reads /input/*.in and writes /output/<stem>.out;
local test reads one snapshot from argv[1] or stdin and prints
{"ranked": [...]}. Picks are <= 10 ids, each a game with visits < 25000,
no duplicates. Deterministic (pure stdlib, no randomness).
"""
import glob
import json
import math
import os
import sys

TARGET = 100000.0
MAX_VISITS = 25000.0
MAX_PICKS = 10

GAMMA = 0.95
ALPHA_MU = 0.9
POS_CAP = 1.6
NEG_DIV = 0.40
Q_MID = -0.0145
Q_SCALE = 0.0025
EMPTY_W = 0.90

# Prior variance of the true log-growth slope, used when the Huber slope
# is shrunk toward the platform drift in extract_game.
TAU2 = 0.0144

# Fixed full-fit weights (9 non-empty weeks, n=1725, 68 breakouts).
B0 = -1.162246398361014
B_PROJ = 0.7856124798047425
B_DRIFT = 0.06388267982189627
B_FAV = 0.9169012306893459
B_SESS = 0.8547000968908118
B_AGE = 0.41114246645600677
B_FADE = 0.5019220072879457
B_ZFLAT = 0.25483347056578864
B_R2 = 0.22982101588096512
B_MAXRES = -0.9760438921128957
B_INTER = 0.4311484234288146
B_DROPPEAK = -1.0217763597681868

DCG_W = [1.0 / math.log2(i + 1) for i in range(1, MAX_PICKS + 1)]
DCG_D = [0.0]
for _w in DCG_W:
    DCG_D.append(DCG_D[-1] + _w)


def _num(d, k, default=0.0):
    v = d.get(k, default)
    if v is None:
        return float(default)
    try:
        x = float(v)
        return x if math.isfinite(x) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s)
    return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _sigmoid(x):
    if x >= 0.0:
        return 1.0 / (1.0 + (math.exp(-x) if x < 40.0 else 0.0))
    z = math.exp(x) if x > -40.0 else 0.0
    return z / (1.0 + z)


def _huber_line(y, delta=0.25, iters=6):
    n = len(y)
    if n <= 1:
        return (y[0] if n else 0.0), 0.0, 0.25, 0.0
    w = [1.0] * n
    a, b, stt_c = y[0], 0.0, 0.0
    for _ in range(iters):
        sw = st = sy = stt = sty = 0.0
        for i in range(n):
            wi, yi = w[i], y[i]
            sw += wi
            st += wi * i
            sy += wi * yi
            stt += wi * i * i
            sty += wi * i * yi
        den = sw * stt - st * st
        if abs(den) < 1e-12:
            b = 0.0
            a = sy / max(sw, 1e-12)
            stt_c = 0.0
        else:
            b = (sw * sty - st * sy) / den
            a = (sy - b * st) / sw
            tb = st / sw
            stt_c = max(0.0, stt - sw * tb * tb)
        for i in range(n):
            r = abs(y[i] - (a + b * i))
            w[i] = 1.0 if r <= delta else delta / r
    res = [abs(y[i] - (a + b * i)) for i in range(n)]
    sigma = max(0.10, 1.4826 * _median(res))
    return a, b, sigma, stt_c


def _ols_line(y):
    n = len(y)
    if n <= 1:
        return (y[0] if n else 0.0), 0.0, 0.0
    mt = (n - 1) / 2.0
    my = sum(y) / n
    stt = sum((i - mt) ** 2 for i in range(n))
    sty = sum((i - mt) * (y[i] - my) for i in range(n))
    b = sty / stt if stt > 1e-12 else 0.0
    a = my - b * mt
    ss_tot = sum((v - my) ** 2 for v in y)
    ss_res = sum((y[i] - (a + b * i)) ** 2 for i in range(n))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return a, b, max(0.0, min(1.0, r2))


def _active_series(g):
    daily = g.get("daily_visits")
    if not isinstance(daily, list) or not daily:
        return []
    vals = []
    for x in daily:
        try:
            v = float(x)
            vals.append(max(0.0, v) if math.isfinite(v) else 0.0)
        except (TypeError, ValueError):
            vals.append(0.0)
    age = int(round(_num(g, "days_since_release", len(vals))))
    if 1 <= age < len(vals):
        vals = vals[-age:]
    s = 0
    while s < len(vals) - 1 and vals[s] <= 0.0:
        s += 1
    return vals[s:]


def _estimate_week_drift(games):
    sl_long, sl_any = [], []
    for g in games:
        seq = _active_series(g)
        if len(seq) >= 3:
            _, b, _, _ = _huber_line([math.log(v + 1.0) for v in seq])
            sl_any.append(b)
            if len(seq) >= 10:
                sl_long.append(b)
    if len(sl_long) >= 20:
        return _median(sl_long)
    if len(sl_any) >= 10:
        return _median(sl_any)
    return 0.0


def extract_game(g, mu_week):
    """Per-game features. Returns a dict with everything score_game needs."""
    visits = max(0.0, _num(g, "visits", 0.0))
    favs = max(0.0, _num(g, "favorites", 0.0))
    sess = max(0.0, _num(g, "avg_session_min", 0.0))
    age = max(1.0, _num(g, "days_since_release", 14.0))
    seq = _active_series(g)

    fav_rate = (favs + 1.0) / (visits + 25.0)
    f_fav = _clamp(math.log((fav_rate + 0.005) / 0.055), -2.0, 1.5)
    f_sess = _clamp(math.log((sess + 1.0) / 13.0), -2.0, 1.2)
    if age <= 30.0:
        f_age = 0.25 * (1.0 - age / 30.0)
    elif age <= 150.0:
        f_age = -0.25 * (age - 30.0) / 120.0
    else:
        f_age = -0.25 - 2.5 * math.log(age / 150.0)

    if not seq:
        live = _num(g, "playing", _num(g, "concurrent_players", 0.0))
        v30 = visits + 30.0 * max(live * 12.0, visits / max(age, 1.0))
        z_proj = math.log(max(v30, 1.0) / TARGET)
        return {
            "v30": v30, "z_proj": z_proj, "sig_p": 0.70,
            "d_now": 0.0, "f_fav": f_fav, "f_sess": f_sess,
            "f_age": f_age, "f_fade": 0.0, "r2_ols": 0.0,
            "max_pos_resid": 0.0,
            "z_flat": math.log(max(visits, 1.0) / TARGET),
            "seq": seq,
        }

    n = len(seq)
    y = [math.log(v + 1.0) for v in seq]
    a_f, g_f, sig_r, stt = _huber_line(y)

    tau2 = TAU2
    se2 = (sig_r * sig_r) / stt if stt > 1e-9 else 0.08
    g_shrunk = _clamp((tau2 * g_f + se2 * mu_week) / (tau2 + se2), -0.25, 0.30)

    d_full = max(0.0, math.exp(_clamp(a_f + g_f * (n - 1), 0.0, 20.0)) - 1.0)
    g_eff, d_cand = g_shrunk, d_full
    if n >= 10:
        mid = n // 2
        _, g_e, _, _ = _huber_line(y[: mid + 1])
        a_l, g_l, _, _ = _huber_line(y[mid:])
        accel = _clamp(g_l - g_e, -0.12, 0.12)
        g_eff = _clamp(g_shrunk + 0.25 * accel, -0.25, 0.30)
        d_l = max(0.0, math.exp(_clamp(a_l + g_l * (n - mid - 1), 0.0, 20.0)) - 1.0)
        if accel > 0.02:
            d_cand = 0.6 * d_full + 0.4 * d_l
        elif accel < -0.02:
            d_cand = 0.7 * d_full + 0.3 * d_l

    recent3 = _median(seq[-3:]) if n >= 3 else seq[-1]
    d_now = min(d_cand, 1.65 * max(recent3, 1.0))

    f_fade = 0.0
    if n >= 5:
        gap = max(y[:-2]) - max(y[-2:]) - 0.35
        if gap > 0.0:
            f_fade = -gap

    # Damped mean-reverting 30-day projection (no 100k cap).
    mu_eff = ALPHA_MU * mu_week
    v30, cum_g, gp = visits, 0.0, 1.0
    for _ in range(30):
        gp *= GAMMA
        cum_g += mu_eff + (g_eff - mu_eff) * gp
        v30 += d_now * math.exp(_clamp(cum_g, -10.0, 12.0))

    z_proj = math.log(max(v30, 1.0) / TARGET)
    h_eff = (GAMMA / (1.0 - GAMMA)) * 0.75
    sig_p = math.sqrt(0.1225 + min(se2, 0.04) * h_eff * h_eff)

    _, _, r2_ols = _ols_line(y)
    max_pos_resid = 0.0
    if n >= 3:
        mx = max(y[i] - (a_f + g_f * i) for i in range(n))
        max_pos_resid = max(0.0, mx - 0.30)

    z_flat = math.log(max(visits + 30.0 * d_now, 1.0) / TARGET)

    return {
        "v30": v30, "z_proj": z_proj, "sig_p": sig_p,
        "d_now": d_now, "f_fav": f_fav, "f_sess": f_sess,
        "f_age": f_age, "f_fade": f_fade, "r2_ols": r2_ols,
        "max_pos_resid": max_pos_resid, "z_flat": z_flat, "seq": seq,
    }


def score_game(g, mu_week):
    """Return (probability, v30) for one eligible game."""
    f = extract_game(g, mu_week)
    zp = f["z_proj"]
    # Asymmetric standardisation: positive projections shrink by the real
    # (capped) noise, negative ones are never forgiven for being noisy.
    z_feat = zp / min(f["sig_p"], POS_CAP) if zp >= 0.0 else zp / NEG_DIV

    seq = f["seq"]
    n = len(seq)
    r2 = f["r2_ols"]
    r2_adj = 0.0 if n <= 2 else max(0.0, 1.0 - (1.0 - r2) * (n - 1) / (n - 2))
    drop_peak = 0.0
    if n >= 2:
        y = [math.log(v + 1.0) for v in seq]
        drop_peak = max(0.0, max(y) - y[-1] - 0.25)
    inter = max(0.0, zp) * min(f["f_fav"], f["f_sess"])

    z = (B0 + B_PROJ * z_feat + B_DRIFT * mu_week
         + B_FAV * f["f_fav"] + B_SESS * f["f_sess"]
         + B_AGE * f["f_age"] + B_FADE * f["f_fade"]
         + B_ZFLAT * f["z_flat"] + B_R2 * r2_adj
         + B_MAXRES * f["max_pos_resid"] + B_INTER * inter
         + B_DROPPEAK * drop_peak)
    return _sigmoid(z), f["v30"]


def bayes_optimal_k(probs, q_empty):
    """Exact expected-DCG truncation (Poisson-binomial DP)."""
    m = len(probs)
    if m == 0:
        return 0
    km = min(MAX_PICKS, m)
    p0 = 1.0
    for p in probs:
        p0 *= max(0.0, 1.0 - p)
    E = [0.0] * (km + 1)
    E[0] = EMPTY_W * (q_empty + (1.0 - q_empty) * p0)
    tail = [0.0] * (MAX_PICKS + 1)
    tail[0] = 1.0
    for p in probs[km:]:
        if p <= 1e-6:
            continue
        q = 1.0 - p
        nxt = [0.0] * (MAX_PICKS + 1)
        for c in range(MAX_PICKS + 1):
            v = tail[c]
            if v:
                nxt[c] += v * q
                nxt[MAX_PICKS if c == MAX_PICKS else c + 1] += v * p
        tail = nxt
    ne = 1.0 - q_empty
    for i in range(km):
        pi = probs[i]
        if pi <= 1e-9:
            continue
        dp = list(tail)
        for j in range(km):
            if j == i or probs[j] <= 1e-6:
                continue
            pj, qj = probs[j], 1.0 - probs[j]
            nxt = [0.0] * (MAX_PICKS + 1)
            for c in range(MAX_PICKS + 1):
                v = dp[c]
                if v:
                    nxt[c] += v * qj
                    nxt[MAX_PICKS if c == MAX_PICKS else c + 1] += v * pj
            dp = nxt
        wi = DCG_W[i]
        for k in range(i + 1, km + 1):
            inv_d = 0.0
            for s in range(MAX_PICKS + 1):
                if dp[s]:
                    idx = k if k >= s + 1 else (s + 1 if s + 1 <= MAX_PICKS else MAX_PICKS)
                    inv_d += dp[s] / DCG_D[idx]
            E[k] += ne * wi * pi * inv_d
    best_k, best_v = 0, E[0]
    for k in range(1, km + 1):
        if E[k] > best_v:
            best_v, best_k = E[k], k
    return best_k


def rank_snapshot(snap):
    games = snap.get("games") or []
    mu_week = _estimate_week_drift(games)
    scored = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        if _num(g, "visits", 0.0) >= MAX_VISITS:
            continue
        p, v30 = score_game(g, mu_week)
        scored.append((gid, p, v30))
    scored.sort(key=lambda t: (-t[1], -t[2], t[0]))
    if not scored:
        return []
    # Tiny snapshots (the brief's example) carry too few games to estimate
    # the week drift; just take the single best eligible game.
    if len(games) < 50:
        return [scored[0][0]]
    probs = [t[1] for t in scored]
    q_empty = _sigmoid((Q_MID - mu_week) / Q_SCALE)
    k = bayes_optimal_k(probs, q_empty)
    return [t[0] for t in scored[:k]]


def main():
    in_paths = sorted(glob.glob("/input/*.in"))
    if in_paths:
        os.makedirs("/output", exist_ok=True)
        for p in in_paths:
            stem = os.path.splitext(os.path.basename(p))[0]
            with open(p, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            picks = rank_snapshot(snap)
            with open("/output/%s.out" % stem, "w", encoding="utf-8") as fh:
                json.dump({"ranked": picks}, fh)
        return
    if len(sys.argv) > 1:
        with open(sys.argv[1], "r", encoding="utf-8") as fh:
            snap = json.load(fh)
    else:
        snap = json.load(sys.stdin)
    sys.stdout.write(json.dumps({"ranked": rank_snapshot(snap)}) + "\n")


if __name__ == "__main__":
    main()
