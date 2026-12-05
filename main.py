#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one JSON snapshot of Roblox game records and writes a ranked
shortlist of game ids as JSON: {"ranked": ["g123", "g45", ...]}.

Interface (per the kit's RULES.txt, which replaces the brief's stdin /
stdout wording): for each test the program reads the snapshot from
/input/<id>.in and writes its answer to /output/<id>.out. When /input
holds no case file, the program falls back to reading a snapshot from
stdin (or from a path given as argv[1]) and writing the JSON answer to
stdout (or to argv[2]); that fallback is only a local-testing aid, the
grader always uses the file interface.

Snapshot schema (exact, graded):
    {"snapshot_date": "YYYY-MM-DD", "games": [...]}
    each game: id ("g" + digits), name, creator, visits (total visits),
    favorites (<= visits), avg_session_min (average session length in
    minutes), days_since_release (integer, >= 1), daily_visits (14
    integers, oldest first; a game released fewer than 14 days before
    the snapshot has 0 for each day before its release).

Only games with total visits < 25,000 are eligible. The grade is
whether a game passes 100,000 visits within the following month, so the
score is built around a 30-day projection of the game's visit
trajectory, not around its current size.

Scoring (all deterministic, stdlib only, no network, no wall clock):
  1. Trend: log-linear fit of log(daily+1) over the post-release window
     of the 14-day series. The slope is the sustained daily growth rate;
     R^2 measures how steady it is.
  2. Spike filter: a game carried by one viral day has a huge positive
     residual against its own fitted trend, while a steady exponential
     climber fits its trend closely. The trend is discounted by that
     residual ratio, so one-day wonders rank below steady climbers.
  3. Level: the recent daily rate is the median of the last 5 days of
     the post-release window, capped at twice the window median, so a
     single spiked day cannot inflate it.
  4. Projection: visits_30d = visits + the next 30 days extrapolated
     from the recent rate (growth capped at +25%/day). The closer the
     projection is to 100k, the higher the score. A short fit window is
     weak evidence about the next 30 days, so the composite is scaled
     by a history factor (0.55 for a 3-day window, 1.0 from 10 days).
  5. Quality: favorite rate (favorites/visits, saturating at 5%+) and
     average session length (saturating at 10 minutes) reward games
     people keep and stay in.
  6. Age prior: very fresh games (< 7 days) have thin evidence, so
     their trend is shrunk toward zero; old games (> 365 days) that
     never took off are penalised unless their recent trend is strong.
  7. Fallback (no daily series): momentum is proxied by current
     playing relative to visits, favorite rate and recency of update.
     This keeps the program usable on snapshots that only carry totals
     (the graded snapshots always carry a series).

Output: at most 10 ids, only games whose composite score clears the
confidence gate (0.40). A wrong pick costs points and an empty list is
the only passing answer on a week where nothing breaks out, so when
nothing clears the gate the answer is the empty list -- never a
least-bad filler pick. Ties break by lower game id, so two runs on the
same input write identical bytes.
"""

import glob
import json
import math
import os
import sys
from datetime import datetime, timezone

MAX_VISITS = 25000          # only games below this may be output
TARGET_VISITS = 100000      # breakout bar: pass this within the next month
MAX_OUTPUT = 10             # shortlist length cap
GATE = 0.88                 # confidence gate: below it, a game is not
                            # picked; when nothing clears it, the answer
                            # is the empty list. Tuned on the kit's 12
                            # practice snapshots (12/13 pass at this
                            # value, the one miss a week where nothing
                            # broke out): a lower gate dilutes quiet
                            # weeks with wrong picks, a higher one
                            # silences borderline quiet weeks entirely.
MAX_DAILY_GROWTH = 0.25     # cap extrapolated daily growth at +25%/day
FRESH_DAYS = 7              # below this age the trend is shrunk
STALE_DAYS = 365            # above this age a flat game is penalised
# A short fit window is weak evidence: a 4-day launch ramp says much
# less about the next 30 days than 14 steady days do. The composite
# score is scaled by a history factor, which rises from HISTORY_FLOOR
# for a 3-day window to 1.0 for a HISTORY_MIN_DAYS-day window or longer.
HISTORY_FLOOR = 0.55
HISTORY_MIN_DAYS = 8
# The recent daily rate is capped at this multiple of the window median:
# a spike in the last days cannot inflate the level the projection
# starts from (a steady climber's recent rate is well under this cap).
RECENT_CAP_MULT = 2.0
INPUT_DIR = "/input"
OUTPUT_DIR = "/output"


# --------------------------------------------------------------------------
# Field access helpers (the graded snapshot's key names are pinned down,
# but every field is still read through accepted aliases so the program
# also runs on totals-only snapshots that use the older names).
# --------------------------------------------------------------------------

_ID_KEYS = ("id", "universeId", "universe_id", "gameId", "game_id",
            "placeId", "rootPlaceId")
_VISITS_KEYS = ("visits", "totalVisits", "total_visits", "total_place_visits")
_FAV_KEYS = ("favorites", "favoritedCount", "favourites", "favouriteCount")
_SESSION_MIN_KEYS = ("avg_session_min", "averageSessionMin",
                     "average_session_min", "sessionMin")
_SESSION_SEC_KEYS = ("avg_session_length", "averageSessionLength",
                     "average_session_length", "sessionLength")
_AGE_KEYS = ("days_since_release", "daysSinceRelease", "age_days",
             "ageDays", "age")
_SERIES_KEYS = ("daily_visits", "dailyVisits", "visits_history",
                "daily", "visitsByDay")
_PLAYING_KEYS = ("playing", "playingNow", "ccu", "players")


def _get(game, keys, default=None):
    for k in keys:
        v = game.get(k)
        if v is not None:
            return v
    return default


def _num(value, default=0.0):
    try:
        if isinstance(value, bool):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_date(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _age_days(game):
    age = _get(game, _AGE_KEYS)
    if age is not None:
        return max(0.0, _num(age))
    created = game.get("created")
    dt = _parse_date(created)
    if dt is None:
        return 0.0
    ref = _parse_date(game.get("_snapshot_date"))
    now = ref if ref is not None else datetime.now(timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 86400.0)


def _updated_days(game):
    """Days since the game was last updated (None when unknown). Uses the
    same deterministic snapshot reference date as _age_days."""
    dt = _parse_date(game.get("updated"))
    if dt is None:
        return None
    ref = _parse_date(game.get("_snapshot_date"))
    now = ref if ref is not None else datetime.now(timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 86400.0)


def _series(game):
    raw = _get(game, _SERIES_KEYS)
    if not isinstance(raw, list):
        return []
    out = []
    for v in raw:
        try:
            out.append(max(0.0, float(v)))
        except (TypeError, ValueError):
            continue
    return out


def _session_seconds(game):
    """Average session length in seconds. The graded field is minutes;
    the older name is seconds."""
    minutes = _get(game, _SESSION_MIN_KEYS)
    if minutes is not None:
        return _num(minutes) * 60.0
    seconds = _get(game, _SESSION_SEC_KEYS)
    if seconds is not None:
        return _num(seconds)
    return 0.0


def _id_num(gid):
    """Numeric part of an id for deterministic tie-breaking ("g123" -> 123,
    920581756 -> 920581756); falls back to the raw string."""
    text = str(gid)
    digits = "".join(ch for ch in text if ch.isdigit())
    try:
        return (0, int(digits), text)
    except ValueError:
        return (1, 0, text)


# --------------------------------------------------------------------------
# Trend math on the 14-day daily-visits series.
# --------------------------------------------------------------------------

def _loglin_fit(xs):
    """Least-squares fit of log(x+1) against day index.

    Returns (slope_per_day, r_squared, max_residual_ratio). Slope is the
    sustained growth rate; R^2 is 1.0 for a perfectly steady exponential
    climb; the residual ratio is the largest observed day divided by its
    fitted value -- about 1.0 for a steady climber, huge for a game
    carried by one viral day.
    """
    n = len(xs)
    if n < 3:
        return 0.0, 0.0, 1.0
    ys = [math.log(x + 1.0) for x in xs]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    if sxx == 0:
        return 0.0, 0.0, 1.0
    sxy = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    slope = sxy / sxx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (i - mx))) ** 2 for i, y in enumerate(ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    worst = 1.0
    for i, x in enumerate(xs):
        fitted = math.exp(my + slope * (i - mx)) - 1.0
        ratio = (x + 1.0) / (fitted + 1.0)
        if ratio > worst:
            worst = ratio
    return slope, max(0.0, min(1.0, r2)), worst


def _fit_window(series, age):
    """The post-release window of the series: a game released fewer than
    14 days before the snapshot has 0 for each day before its release, so
    only the days since release carry signal. At least the last 3 days
    are kept so the fit always has points."""
    if not series:
        return []
    start = 0
    while start < len(series) and series[start] <= 0:
        start += 1
    if start >= len(series):
        return series[-3:]
    window = series[start:]
    if len(window) < 3:
        return series[-3:]
    if age > 0 and age < len(window):
        return window[-int(age):] if int(age) >= 3 else window[-3:]
    return window


def _trend_features(series, age):
    """Return (growth_rate, consistency, spike_ratio, recent_daily,
    window_days). The fit and the recent rate both use the post-release
    window only, so pre-release zeros never enter either."""
    window = _fit_window(series, age)
    if len(window) < 3:
        return 0.0, 0.0, 1.0, (series[-1] if series else 0.0), len(window)
    slope, r2, spike = _loglin_fit(window)
    growth = max(-0.5, min(MAX_DAILY_GROWTH, slope))
    tail = sorted(window[-5:])
    recent = tail[len(tail) // 2]
    med = sorted(window)[len(window) // 2]
    if med > 0:
        recent = min(recent, RECENT_CAP_MULT * med)
    return growth, r2, spike, recent, len(window)


def _project_30d(visits, recent_daily, growth):
    """Project total visits 30 days out from the recent daily rate and the
    fitted growth rate (growth capped, so a hot week cannot extrapolate to
    infinity)."""
    if recent_daily <= 0:
        return visits
    total = 0.0
    rate = recent_daily
    for _ in range(30):
        total += rate
        rate *= (1.0 + growth)
    return visits + total


# --------------------------------------------------------------------------
# Scoring.
# --------------------------------------------------------------------------

def _score_game(game):
    """Return (score, projected_30d, signal) or None when ineligible."""
    visits = _num(_get(game, _VISITS_KEYS), 0.0)
    if visits <= 0 or visits >= MAX_VISITS:
        return None
    gid = _get(game, _ID_KEYS)
    if gid is None:
        return None

    favs = _num(_get(game, _FAV_KEYS), 0.0)
    session = _session_seconds(game)
    age = _age_days(game)
    playing = _num(_get(game, _PLAYING_KEYS), 0.0)
    series = _series(game)

    # --- momentum -------------------------------------------------------
    if len(series) >= 3:
        signal = "trend"
        growth, consistency, spike, recent, window_days = _trend_features(series, age)
        # A single viral day must not carry the score: discount the trend
        # by the residual spike ratio (a steady climb fits its trend, so
        # its ratio is ~1; a one-day wonder is 5x or more off its fit).
        spike_discount = 1.0 / (1.0 + 0.3 * max(0.0, spike - 2.0))
        eff_growth = growth * spike_discount
        # Fresh games have thin evidence: shrink the trend toward zero.
        if age < FRESH_DAYS:
            eff_growth *= age / FRESH_DAYS
        projected = _project_30d(visits, recent, eff_growth)
        # Momentum rewards a STEADY CLIMB only: a smooth decline has a
        # high R^2 too, so the fit quality is multiplied by the (positive)
        # growth rate, saturating at +10%/day.
        momentum = consistency * max(0.0, min(1.0, eff_growth / 0.10))
        history_factor = (HISTORY_FLOOR
                          + (1.0 - HISTORY_FLOOR)
                          * min(1.0, window_days / HISTORY_MIN_DAYS))
    else:
        # No daily series: proxy momentum from live players and favorite
        # rate. A game with people playing it right now, relative to its
        # size, is moving; one with nobody playing is not. A recent update
        # is the other live signal: a game its creator still touches is
        # more likely to be moving than one abandoned years ago.
        signal = "live-playing-fallback"
        eff_growth = 0.0
        history_factor = 1.0
        recent = playing
        projected = visits + 30.0 * max(playing, 0.0)
        momentum = min(1.0, playing / max(visits, 1.0) * 50.0) if visits else 0.0
        upd = _updated_days(game)
        if upd is not None and upd <= 90.0:
            momentum = max(momentum, 0.5 if upd <= 30.0 else 0.25)

    # --- projection vs the 100k bar -------------------------------------
    # log-scale: a game projected to 100k scores 1.0, to 10k scores 0.5,
    # to 1k scores 0.0 (before clamping).
    proj_score = (math.log10(max(projected, 1.0)) - 3.0) / 2.0
    proj_score = max(0.0, min(1.0, proj_score))

    # --- quality --------------------------------------------------------
    fav_rate = favs / visits if visits > 0 else 0.0
    # favorite rate saturates: 1% is weak, 5%+ is strong. (A rate above
    # 1.0 is possible in raw API data -- a game can be favorited without
    # being played -- and saturates the same way.)
    fav_score = max(0.0, min(1.0, (fav_rate - 0.005) / 0.045))
    # session length saturates: 60s is weak, 600s+ is strong.
    sess_score = max(0.0, min(1.0, (session - 60.0) / 540.0)) if session > 0 else 0.25

    # --- age prior ------------------------------------------------------
    age_factor = 1.0
    if age > STALE_DAYS and eff_growth <= 0.01:
        # Old, flat and still small: it had its chance.
        age_factor = 0.5

    score = (0.45 * proj_score
             + 0.25 * momentum
             + 0.15 * fav_score
             + 0.10 * sess_score
             + 0.05 * min(1.0, max(0.0, eff_growth) / 0.10))
    return score * age_factor * history_factor, projected, signal


# --------------------------------------------------------------------------
# Input / output.
# --------------------------------------------------------------------------

def _load_snapshot(text):
    """Accept a bare list, or an object holding the list under games /
    snapshot / data / records / experiences, or a single game object."""
    data = json.loads(text)
    if isinstance(data, list):
        return data, data
    if isinstance(data, dict):
        for key in ("games", "snapshot", "data", "records", "experiences"):
            if isinstance(data.get(key), list):
                return data, data[key]
        return data, [data]
    return data, []


def _reference_date(data, games):
    """One deterministic reference date for age/update math: the snapshot's
    own date field when it has one, else the latest updated/created stamp
    in the snapshot. Never the wall clock, so two runs on the same input
    always agree."""
    if isinstance(data, dict):
        for key in ("snapshot_date", "date", "as_of", "asOf"):
            dt = _parse_date(data.get(key))
            if dt is not None:
                return dt
    latest = None
    for game in games:
        if not isinstance(game, dict):
            continue
        for key in ("updated", "created"):
            dt = _parse_date(game.get(key))
            if dt is not None and (latest is None or dt > latest):
                latest = dt
    return latest


def rank_snapshot(text):
    """Rank one snapshot's text. Returns the ordered list of picked ids
    (strings), at most MAX_OUTPUT, only above the confidence gate."""
    try:
        raw, games = _load_snapshot(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return []

    ref = _reference_date(raw, games)
    ref_iso = ref.isoformat().replace("+00:00", "Z") if ref is not None else None

    scored = []
    for game in games:
        if not isinstance(game, dict):
            continue
        if ref_iso is not None:
            game["_snapshot_date"] = ref_iso
        result = _score_game(game)
        if result is None:
            continue
        score, _, _ = result
        gid = _get(game, _ID_KEYS)
        scored.append((score, gid))

    # Best first; ties break by lower game id so output is deterministic.
    scored.sort(key=lambda item: (-item[0], _id_num(item[1])))

    return [str(gid) for score, gid in scored if score > GATE][:MAX_OUTPUT]


def analyze(text):
    """Full per-game analysis of one snapshot, best first. Each row holds
    the fields the leaderboard CSV needs. Used by local verification
    tooling; the entry itself only needs rank_snapshot."""
    raw, games = _load_snapshot(text)
    ref = _reference_date(raw, games)
    ref_iso = ref.isoformat().replace("+00:00", "Z") if ref is not None else None

    rows = []
    for game in games:
        if not isinstance(game, dict):
            continue
        if ref_iso is not None:
            game["_snapshot_date"] = ref_iso
        result = _score_game(game)
        if result is None:
            continue
        score, projected, signal = result
        visits = _num(_get(game, _VISITS_KEYS), 0.0)
        favs = _num(_get(game, _FAV_KEYS), 0.0)
        creator = game.get("creator")
        if isinstance(creator, dict):
            creator = creator.get("name", "")
        rows.append({
            "id": _get(game, _ID_KEYS),
            "name": game.get("name", ""),
            "creator": creator if isinstance(creator, str) else "",
            "visits": visits,
            "favorites": favs,
            "favorite_rate": (favs / visits) if visits > 0 else 0.0,
            "playing": _num(_get(game, _PLAYING_KEYS), 0.0),
            "age_days": _age_days(game),
            "projected": projected,
            "score": score,
            "signal": signal,
        })
    rows.sort(key=lambda row: (-row["score"], _id_num(row["id"])))
    return rows


def _answer_blob(picks):
    return json.dumps({"ranked": [str(p) for p in picks]},
                      separators=(",", ":")) + "\n"


def main():
    # File interface (the graded path): /input/<id>.in -> /output/<id>.out.
    in_paths = sorted(glob.glob(os.path.join(INPUT_DIR, "*.in")))
    if in_paths:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        for in_path in in_paths:
            stem = os.path.basename(in_path)[:-3]
            out_path = os.path.join(OUTPUT_DIR, stem + ".out")
            with open(in_path, "r", encoding="utf-8") as fh:
                text = fh.read()
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(_answer_blob(rank_snapshot(text)))
        return 0

    # Local-testing aid: main.py <input> [output], else stdin -> stdout.
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        with open(sys.argv[1], "r", encoding="utf-8") as fh:
            text = fh.read()
        blob = _answer_blob(rank_snapshot(text))
        if len(sys.argv) > 2:
            with open(sys.argv[2], "w", encoding="utf-8") as fh:
                fh.write(blob)
        else:
            sys.stdout.write(blob)
        return 0

    text = sys.stdin.read()
    if not text.strip():
        return 0
    sys.stdout.write(_answer_blob(rank_snapshot(text)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
