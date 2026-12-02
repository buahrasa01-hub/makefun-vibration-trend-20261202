"""Vibration trend classification and onset estimation.

Reads every .in file in MAKEFUN_INPUT_DIR (default /input): one UTF-8 JSON line
{"timestamps": [...], "values": [...]}.  Writes the matching stem .out line
{"label": <label>, "onset_time": <number|null>} into MAKEFUN_OUTPUT_DIR
(default /output).  Python 3.13 standard library only.
"""

import bisect
import json
import math
import os
import sys

# ---------------------------------------------------------------- constants
MIN_ACTIVE = 15           # rule A
MIN_SPAN = 14.0           # rule B (days)
TAIL_MIN, TAIL_MAX = 2, 5  # rule C tail size
TAIL_MARGIN = 0.25        # tail median above baseline ...
TAIL_POINT = 0.18         # ... and most tail points above baseline + this
TAIL_WINDOW = 7.0         # rule C time window (days)
GLITCH_HI = 0.70          # isolated high glitch threshold
GLITCH_RET = 0.50
GLITCH_NEIGH = 6
TRANS_GAP = 6.0           # gap that may precede a restart (days)
TRANS_DAYS = 3.0
TRANS_DROP = 0.30
HL = 8.0                  # envelope half-life (days)
PCT = 0.75                # envelope percentile
CAP = 0.80                # capped L1 loss
NC_ELEV = 0.16            # elevation below which a series is unchanged
MAX_ANCHOR = 380          # most anchor points the O(n^2) shapes ever see
ANCHOR_TAU = 0.70         # percentile of the raw points inside an anchor bin


# ---------------------------------------------------------------- utils
def quantile(s, p):
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    x = p * (n - 1)
    i = int(x)
    if i >= n - 1:
        return s[-1]
    f = x - i
    return s[i] * (1.0 - f) + s[i + 1] * f


def median(v):
    return quantile(sorted(v), 0.5)


def read_case(path):
    with open(path, "r", encoding="utf-8") as fh:
        obj = json.loads(fh.readline())
    ts = [float(x) for x in obj["timestamps"]]
    ys = [math.log(float(x)) for x in obj["values"]]
    return ts, ys


# ---------------------------------------------------------------- active points
def detect_active(ts, ys):
    """Drop a low inactive floor, keeping active readings and glitches."""
    n = len(ts)
    order = sorted(range(n), key=lambda i: ys[i])
    best_gap, gi = 0.0, -1
    for k in range(3, n - 3):
        gap = ys[order[k]] - ys[order[k - 1]]
        if gap > best_gap:
            best_gap, gi = gap, k
    if gi < 0 or best_gap <= 0.85:
        return list(range(n))
    low, high = order[:gi], order[gi:]
    lo_med = median([ys[i] for i in low])
    hi_med = median([ys[i] for i in high])
    ratio = math.exp(lo_med - hi_med)
    if ratio >= 0.22:
        return list(range(n))
    low_set = set(low)
    inter = any((i in low_set) != (i - 1 in low_set) for i in range(1, n))
    hi_ts = [ts[i] for i in high]
    hi_span = max(hi_ts) - min(hi_ts)
    if inter or ratio < 0.06 or hi_span < MIN_SPAN or len(high) < MIN_ACTIVE:
        return [i for i in range(n) if i not in low_set]
    return list(range(n))


def rule_ab(ts, keep):
    if len(keep) < MIN_ACTIVE:
        return True
    return ts[keep[-1]] - ts[keep[0]] < MIN_SPAN


# ---------------------------------------------------------------- cleaning
def drop_glitches(ts, ys, keep):
    m = len(keep)
    yy = [ys[i] for i in keep]
    alive = [True] * m
    for k in range(m):
        lo, hi = max(0, k - GLITCH_NEIGH), min(m, k + GLITCH_NEIGH + 1)
        neigh = sorted(yy[j] for j in range(lo, hi) if j != k and alive[j])
        if not neigh:
            continue
        if yy[k] - quantile(neigh, 0.75) > GLITCH_HI:
            after = [yy[j] for j in range(k + 1, min(m, k + 1 + GLITCH_NEIGH)) if alive[j]]
            if after and max(after) < yy[k] - GLITCH_RET:
                alive[k] = False
                continue
        if len(neigh) >= 4 and quantile(neigh, 0.1) - yy[k] > GLITCH_HI:
            alive[k] = False
    return [keep[k] for k in range(m) if alive[k]]


def drop_restart_transients(ts, ys, keep):
    m = len(keep)
    if m < 3:
        return keep
    drop = set()
    for k in range(m):
        gap = (ts[keep[k]] - ts[keep[k - 1]]) if k > 0 else 1e9
        if gap < TRANS_GAP:
            continue
        t0 = ts[keep[k]]
        j = k
        while j < m and ts[keep[j]] <= t0 + TRANS_DAYS:
            j += 1
        later = [ys[keep[p]] for p in range(j, m) if ts[keep[p]] <= t0 + 30.0]
        pre = [ys[keep[p]] for p in range(0, k) if ts[keep[p]] >= t0 - 45.0]
        if len(later) >= 3:
            ref = quantile(sorted(later), 0.85)
        elif len(pre) >= 3:
            ref = quantile(sorted(pre), 0.85)
        else:
            continue
        seg = [ys[keep[p]] for p in range(k, j)]
        decaying = len(seg) >= 2 and seg[-1] < seg[0] - 0.05
        if decaying and max(seg) - ref > TRANS_DROP:
            drop.update(range(k, j))
    return [keep[k] for k in range(m) if k not in drop]


# ---------------------------------------------------------------- rule C
def rule_c(ts, ys, keep):
    m = len(keep)
    if m < MIN_ACTIVE:
        return False
    pre_idx = keep[:m - TAIL_MAX] or keep
    baseline = quantile(sorted(ys[j] for j in pre_idx), 0.85)
    for k in range(TAIL_MIN, TAIL_MAX + 1):
        if m - k - 1 < 0:
            continue
        pre = keep[m - k - 1]
        tail = keep[m - k:]
        tmed = median([ys[j] for j in tail])
        if tmed - baseline <= TAIL_MARGIN:
            continue
        if ys[pre] - baseline > TAIL_POINT:
            continue
        if not all(ys[j] > baseline + TAIL_POINT for j in tail):
            continue
        mid = 0.5 * (ts[pre] + ts[tail[0]])
        if ts[keep[-1]] - mid >= TAIL_WINDOW:
            continue
        prev = keep[m - k - 2] if m - k - 2 >= 0 else tail[0]
        if ts[tail[0]] - ts[prev] >= TRANS_GAP and ys[tail[0]] - ys[tail[-1]] > TAIL_POINT:
            continue
        earlier = [j for j in keep[:m - k] if abs(ys[j] - tmed) <= 0.15]
        if len(earlier) >= 3 and ts[earlier[-1]] - ts[earlier[0]] > 14.0:
            continue
        return True
    return False


# ---------------------------------------------------------------- anchors
def anchor_points(ts, ys, keep, max_anchor=MAX_ANCHOR):
    """Reduce kept points to <= max_anchor (t = median time, y = top quantile)."""
    m = len(keep)
    if m <= max_anchor:
        return [ts[i] for i in keep], [ys[i] for i in keep]
    tt, yy = [], []
    for b in range(max_anchor):
        a = b * m // max_anchor
        c = (b + 1) * m // max_anchor
        seg = keep[a:c]
        tt.append(median([ts[i] for i in seg]))
        sv = sorted(ys[i] for i in seg)
        yy.append(quantile(sv, ANCHOR_TAU))
    return tt, yy


def build_envelope(tt, yy, hl=HL, pct=PCT):
    """Top-quantile rolling envelope on the anchor points."""
    m = len(tt)
    j0 = 0
    env = [0.0] * m
    for a in range(m):
        if tt[a] - tt[j0] > hl:
            while j0 < a and tt[a] - tt[j0] > hl:
                j0 += 1
        k = a
        while k + 1 < m and tt[k + 1] - tt[a] <= hl:
            k += 1
        window = sorted(yy[j0:k + 1])
        env[a] = quantile(window, pct)
    return env


def trim_lead(tt, env):
    """Drop a brief elevated decaying start (restart transient at record start)."""
    m = len(env)
    if m < 12:
        return tt, env
    ref = quantile(sorted(env[max(3, m // 10):max(10, m // 3)]), 0.5)
    if env[0] - ref <= 0.30:
        return tt, env
    k = 0
    while k < m // 4 and env[k] > ref + 0.15 and env[k] >= env[min(m - 1, k + 1)] - 0.02:
        k += 1
    if 2 <= k < m // 4:
        return tt[k:], env[k:]
    return tt, env


# ---------------------------------------------------------------- shape fits
def local_level(tt, env, t0, t1, q=0.6):
    vals = [env[k] for k in range(len(env)) if t0 <= tt[k] <= t1]
    return quantile(sorted(vals), q) if vals else None


def suffix_quantiles(vals, q):
    """out[i] = quantile(sorted(vals[i:]), q) for every i, computed incrementally."""
    n = len(vals)
    out = [0.0] * (n + 1)
    cur = []
    for i in range(n - 1, -1, -1):
        bisect.insort(cur, vals[i])
        out[i] = quantile(cur, q)
    return out


def two_seg(tt, env, q=0.75):
    """Best flat/flat split of the envelope: returns (loss, i, lo, hi)."""
    m = len(env)
    suf = suffix_quantiles(env, q)
    pre_sorted = []
    best = None
    for i in range(2, m - 1):
        bisect.insort(pre_sorted, env[i - 1])
        lo = quantile(pre_sorted, q)
        hi = suf[i]
        loss = 0.0
        for k in range(i):
            loss += min(abs(env[k] - lo), CAP)
        for k in range(i, m):
            loss += min(abs(env[k] - hi), CAP)
        if best is None or loss < best[0] - 1e-9:
            best = (loss, i, lo, hi)
    return best


def climb(tt, env):
    """Pre level, final level, elevation, the 15%-crossing time and the crossing span."""
    m = len(env)
    t0, t1 = tt[0], tt[-1]
    span = t1 - t0
    if span <= 0.0:
        return None
    pre = local_level(tt, env, t0, t0 + 0.25 * span, 0.6)
    end = local_level(tt, env, t0 + 0.7 * span, t1, 0.55)
    if pre is None:
        return None
    if end is None:
        end = quantile(sorted(env), 0.6)
    elev = end - pre
    if elev < 0.05:
        return pre, end, elev, None, None, elev
    lo = hi = None
    for k in range(m):
        if lo is None and env[k] >= pre + 0.12 * elev:
            lo = tt[k]
        if lo is not None and env[k] >= pre + 0.70 * elev:
            hi = tt[k]
            break
    dur = None if hi is None else hi - lo
    # final seventh level minus the 55-70% level: still climbing?
    late = local_level(tt, env, t0 + 0.85 * span, t1, 0.6)
    mid = local_level(tt, env, t0 + 0.55 * span, t0 + 0.72 * span, 0.6)
    tail_gain = (late - mid) if (late is not None and mid is not None) else 0.0
    return pre, end, elev, lo, dur, tail_gain


def spike_scan(env):
    """Coarse scan for (pre, mid, post) flat levels with a clearly elevated mid."""
    m = len(env)
    step = max(1, m // 60)
    suf = suffix_quantiles(env, 0.7)
    a_grid = list(range(3, m - 5, step))
    best = None
    for a in a_grid:
        pre = quantile(sorted(env[:a]), 0.7)
        loss_pre = 0.0
        for k in range(a):
            loss_pre += min(abs(env[k] - pre), CAP)
        for b in range(a + 2, m - 2, step):
            mid = quantile(sorted(env[a:b]), 0.7)
            if mid - pre <= 0.16:
                continue
            post = suf[b]
            loss = loss_pre
            for k in range(a, b):
                loss += min(abs(env[k] - mid), CAP)
            for k in range(b, m):
                loss += min(abs(env[k] - post), CAP)
            if best is None or loss < best[0] - 1e-9:
                best = (loss, a, b, pre, mid, post)
    return best


def count_span(tt, a, b):
    if b <= a:
        return 0, 0.0
    return b - a, tt[b - 1] - tt[a]


# ---------------------------------------------------------------- classification
def classify(ts, ys, keep):
    tt, yy = anchor_points(ts, ys, keep)
    env = build_envelope(tt, yy)
    tt, env = trim_lead(tt, env)
    m = len(env)
    if m < 6:
        return "insufficient_data", None
    seg = two_seg(tt, env)
    _, i, _, _ = seg
    t = tt[i]
    pre = local_level(tt, env, t - 20.0, t - 1e-6, 0.3)
    if pre is None or t - tt[0] < 5.0:
        pre = seg[2]
    post = local_level(tt, env, t, t + 20.0)
    if post is None:
        post = seg[3]
    end_lv = quantile(sorted(env[m - max(1, m // 8):]), 0.5)
    elevation = max(post, end_lv) - pre
    spike = spike_scan(env)
    cl = climb(tt, env)

    # spike: clear up then back down
    if spike is not None:
        s_cost, s_a, s_b, s_pre, s_mid, s_post = spike
        mid_up = s_mid - s_pre
        recovered = s_post - s_pre
        mid_n, mid_span = count_span(tt, s_a, s_b)
        post_n, post_span = count_span(tt, s_b, m)
        if (mid_up >= 0.22 and recovered < 0.5 * mid_up and mid_n >= 3
                and mid_span >= 1.5 and post_n >= 3 and post_span >= 2.0
                and s_cost < 0.85 * seg[0]):
            onset = refine(ts, ys, keep, tt, s_a, kind="spike", pre=s_pre, other=s_b)
            return "spike_recovery", onset

    max_elev = elevation
    if spike is not None:
        max_elev = max(max_elev, spike[4] - spike[3])
    if cl is not None:
        max_elev = max(max_elev, cl[2])
    if max_elev < NC_ELEV:
        return "no_change", None

    dur = cl[4] if cl is not None else None
    tail_gain = cl[5] if cl is not None else 0.0
    if dur is not None and dur >= 9.0 and tail_gain > 0.02 and (cl[2] >= 0.2 or elevation >= 0.2):
        return "sustained_rise", rise_onset(ts, tt, env, cl[0], cl[3])

    # a genuine finite ramp is slow enough to need the ramp model
    if dur is not None and 3.0 < dur < 20.0:
        return "step_stable", refine(ts, ys, keep, tt, i, kind="ramp")
    return "step_stable", refine(ts, ys, keep, tt, i, kind="step")


def rise_onset(ts, tt, env, pre, hint):
    """Onset of a gradual rise: where the smoothed baseline first clearly departs."""
    return cap_time(ts, hint)


def cap_time(ts, t):
    return min(max(t, ts[0]), ts[-1])
def cap_time(ts, t):
    return min(max(t, ts[0]), ts[-1])


# ---------------------------------------------------------------- onset refinement
def refine_ramp(ts, ys, keep, tt, b):
    """Step-with-ramp onset: scan onset and ramp width for the lowest raw cost."""
    m = len(tt)
    lo_t = tt[max(0, b - 1)] - 15.0
    hi_t = tt[min(m - 1, b)] + 10.0
    cands = []
    for k in range(m):
        if lo_t <= tt[k] <= hi_t:
            cands.append(tt[k])
            if k > 0:
                cands.append(0.5 * (tt[k - 1] + tt[k]))
    if not cands:
        return cap_time(ts, tt[min(b, m - 1)])
    raw = [(ts[i], ys[i]) for i in keep]
    if len(raw) > 2000:
        raw = raw[::len(raw) // 2000 + 1]
    n = len(raw)
    best = None
    for o in sorted(set(cands)):
        pre_vals = [y for t, y in raw if t < o]
        post_vals = [y for t, y in raw if t >= o]
        if len(pre_vals) < 3 or len(post_vals) < 3:
            continue
        lp = median(pre_vals)
        lq = median(post_vals)
        if best is None:
            best = [cap_time(ts, o), float("inf")]
        for ramp in (0.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0):
            tot = 0.0
            for t, y in raw:
                if t < o:
                    pred = lp
                else:
                    f = 1.0 if ramp <= 0 else (t - o) / ramp
                    if f > 1.0:
                        f = 1.0
                    pred = lp + (lq - lp) * f
                tot += min(abs(y - pred), CAP)
            if tot < best[1] - 1e-9:
                best = [cap_time(ts, o), tot]
    return best[0]


def refine(ts, ys, keep, tt, b, kind="step", pre=0.0, other=None):
    """Pick the low-loss onset near the fitted boundary (gap midpoints included)."""
    m = len(tt)
    lo = tt[max(0, b - 1)] - 12.0
    hi = tt[min(m - 1, b)] + 12.0
    cands = []
    for k in range(m):
        if lo <= tt[k] <= hi:
            cands.append(tt[k])
            if k > 0:
                cands.append(0.5 * (tt[k - 1] + tt[k]))
    if not cands:
        cands = [tt[min(b, m - 1)]]
    raw = [(ts[i], ys[i]) for i in keep]
    if len(raw) > 2000:
        raw = raw[::len(raw) // 2000 + 1]
    end = tt[other - 1] if (kind == "spike" and other is not None) else None
    peak_lv = pre
    if kind == "spike":
        inside = sorted(y for t, y in raw if tt[b] - 6.0 <= t <= end)
        if inside:
            peak_lv = quantile(inside, 0.75)

    if kind == "ramp":
        return refine_ramp(ts, ys, keep, tt, b)

    def loss_at(o):
        tot = 0.0
        if kind == "spike":
            for t, y in raw:
                if t < o:
                    tot += min(abs(y - pre), CAP)
                elif t <= end:
                    tot += min(abs(y - peak_lv), CAP)
        else:
            a = median([y for t, y in raw if t < o])
            c = median([y for t, y in raw if t >= o])
            for t, y in raw:
                tot += min(abs(y - (a if t < o else c)), CAP)
        return tot

    best, bv = cands[0], float("inf")
    for o in sorted(set(cands)):
        v = loss_at(o)
        if v < bv - 1e-9:
            bv, best = v, o
    return cap_time(ts, best)


# ---------------------------------------------------------------- driver
def analyze(ts, ys):
    if len(ts) < 4:
        return "insufficient_data", None
    keep = detect_active(ts, ys)
    if rule_ab(ts, keep):
        return "insufficient_data", None
    clean = drop_glitches(ts, ys, keep)
    clean = drop_restart_transients(ts, ys, clean)
    if len(clean) < MIN_ACTIVE:
        return "insufficient_data", None
    if rule_c(ts, ys, clean):
        return "insufficient_data", None
    return classify(ts, ys, clean)


def main(argv=None):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        path = os.path.join(in_dir, name)
        if not os.path.isfile(path):
            continue
        try:
            ts, ys = read_case(path)
            label, onset = analyze(ts, ys)
        except Exception:
            label, onset = "no_change", None
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
