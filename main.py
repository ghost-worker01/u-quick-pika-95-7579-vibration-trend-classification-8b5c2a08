"""Vibration trend classifier: label + onset for irregular vibration series.

Log-space floor split, glitch removal, binned-median changepoint search,
shape classification (step / rise / spike), and the insufficient-data
rules A / B / C from the bounty brief. Standard library only, deterministic.
"""
import json
import math
import os
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def _mad_sigma(xs):
    if not xs:
        return 0.0
    m = median(xs)
    return 1.4826 * median([abs(x - m) for x in xs])


def _floor_active(t, y):
    """Return indices of active readings. Low inactive (floor) readings are
    separated from the active cluster by the largest log-gap in the sorted
    readings. A split is
    accepted when the clusters are far apart (>=0.8 dex, as in most floor
    cases) or when the low cluster recurs through the whole series while
    the high cluster is present from the start (interleaved floor, as in
    the dev spike case) -- a clean step, whose low cluster is confined
    before the onset, fails both guards and is not split."""
    n = len(y)
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    best_gap, best_j = 0.0, -1
    for j in range(1, n - 2):
        g = ys[j + 1] - ys[j]
        if g > best_gap:
            best_gap, best_j = g, j
    if best_j < 0 or best_gap < 0.12:
        return list(range(n))
    lo_idx = order[:best_j + 1]
    hi_idx = order[best_j + 1:]
    if median([y[i] for i in hi_idx]) - median([y[i] for i in lo_idx]) < 0.35:
        return list(range(n))
    span = t[-1] - t[0]
    diff_ok = (median([y[i] for i in hi_idx])
               - median([y[i] for i in lo_idx]) >= 0.8)
    time_ok = (max(t[i] for i in lo_idx) >= t[0] + 0.9 * span
               and min(t[i] for i in hi_idx) <= t[0] + 0.1 * span)
    if diff_ok or time_ok:
        thr = 0.5 * (ys[best_j] + ys[best_j + 1])
        return [i for i in range(n) if y[i] > thr]
    return list(range(n))


def _deglitch(idx, y):
    """Drop isolated spikes: a reading far from the median of its neighbours
    on both sides. Returns (kept_indices, glitch_indices)."""
    keep, glitch = [], []
    m = len(idx)
    for k, i in enumerate(idx):
        nb = [y[idx[j]] for j in range(max(0, k - 3), min(m, k + 4)) if j != k]
        if not nb:
            keep.append(i)
            continue
        med = median(nb)
        if abs(y[i] - med) > 0.40:
            # a real step edge agrees with one side; a glitch with neither
            left = [y[idx[j]] for j in range(max(0, k - 3), k)]
            right = [y[idx[j]] for j in range(k + 1, min(m, k + 4))]
            dl = abs(y[i] - median(left)) if left else 0.0
            dr = abs(y[i] - median(right)) if right else 0.0
            if (not left or dl > 0.30) and (not right or dr > 0.30):
                glitch.append(i)
                continue
        keep.append(i)
    return keep, glitch


def _bins(t, y, idx):
    """Adaptive time bins of active readings; returns (bin_time, bin_med)."""
    if not idx:
        return [], []
    span = t[idx[-1]] - t[idx[0]]
    width = max(1.0, span / 40.0)
    bins, cur = [], []
    start = t[idx[0]]
    for i in idx:
        if t[i] - start >= width and cur:
            bins.append(cur)
            cur = []
            start = t[i]
        cur.append(i)
    if cur:
        bins.append(cur)
    bt = [median([t[i] for i in b]) for b in bins]
    bm = [median([y[i] for i in b]) for b in bins]
    return bt, bm, bins


def _slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (yy - my) for x, yy in zip(xs, ys)) / den


def _l1(xs, c):
    return sum(abs(x - c) for x in xs)


def _fit_models(bt, bm, sig, thr_sig):
    """Fit flat / step / rise / spike models on binned medians (L1 loss).
    Returns list of (penalised_loss, kind, tau_bin, l0, extra) sorted."""
    nb = len(bm)
    pen = 0.5 * sig * nb
    l_all = median(bm)
    loss0 = _l1(bm, l_all)
    out = [(loss0, "flat", 0, l_all, None)]
    # step: flat then flat
    best1 = None
    for s in range(2, nb - 2):
        l0, l1 = median(bm[:s]), median(bm[s:])
        if l1 - l0 < thr_sig:
            continue
        loss = _l1(bm[:s], l0) + _l1(bm[s:], l1)
        if best1 is None or loss < best1[0]:
            best1 = (loss, s, l0, l1)
    if best1 is not None:
        out.append((best1[0], "step", best1[1], best1[2], best1[3]))
    # rise: flat then linear (slope >= 0)
    best2 = None
    for s in range(2, nb - 2):
        l0 = median(bm[:s])
        sl = _slope(bt[s:], bm[s:])
        if sl <= 0:
            continue
        a = bm[s]
        loss = _l1(bm[:s], l0) + sum(
            abs(b - (a + sl * (x - bt[s]))) for x, b in zip(bt[s:], bm[s:]))
        if l0 is not None and bm[-1] - l0 < thr_sig:
            continue
        if best2 is None or loss < best2[0]:
            best2 = (loss, s, l0, sl)
    if best2 is not None:
        out.append((best2[0] + pen, "rise", best2[1], best2[2], best2[3]))
    # spike: flat, elevated middle, flat back near the pre level
    best3 = None
    for s in range(2, nb - 3):
        pre = median(bm[:s])
        for e in range(s + 2, nb - 1):
            mid = median(bm[s:e])
            rec = median(bm[e:])
            if mid - pre < thr_sig:
                continue
            if abs(rec - pre) > max(0.06, 2.0 * sig):
                continue
            l0 = median(bm[:s] + bm[e:])
            loss = (_l1(bm[:s], l0) + _l1(bm[s:e], mid)
                    + _l1(bm[e:], l0))
            if best3 is None or loss < best3[0]:
                best3 = (loss, s, l0, (mid, e))
    if best3 is not None:
        out.append((best3[0] + pen, "spike", best3[1], best3[2], best3[3]))
    out.sort(key=lambda r: r[0])
    return out, loss0, pen


def _refine_onset(t, y, keep, bt, bm, tau, l0, sig, thr_sig):
    """All sustained crossings of l0+thr_cross from the start of the
    series, each with the following week above l0+thr_sig (so a slow
    pre-change drift cannot trigger it). A model tau that lands late
    (accelerating rise) must not hide the true onset. Returns a list
    of candidate onset times, earliest first."""
    thr = l0 + max(0.05, 2.0 * sig)
    cands = []
    for k, i in enumerate(keep):
        if y[i] <= thr:
            continue
        nxt = [y[j] for j in keep[k + 1:k + 4]]
        if sum(1 for v in nxt if v > thr) < 2:
            continue
        win = [y[j] for j in keep[k + 1:] if t[j] <= t[i] + 5.0]
        if len(win) < 2:
            win = [y[j] for j in keep[k + 1:] if t[j] <= t[i] + 10.0]
        if len(win) < 2:
            win = [y[j] for j in keep[k + 1:k + 4]]
        if not win or median(win) <= l0 + thr_sig:
            continue
        pos = k
        bar = l0 + max(0.05, 1.5 * sig)
        steps = 0
        while (pos > 0 and steps < 3 and y[keep[pos - 1]] > bar
               and t[keep[pos]] - t[keep[pos - 1]] < 5.0):
            pos -= 1
            steps += 1
        onset = 0.5 * (t[keep[pos - 1]] + t[keep[pos]]) if pos > 0 else t[keep[pos]]
        if not cands or onset > cands[-1] + 1.0:
            cands.append(onset)
        if len(cands) >= 6:
            break
    if not cands:
        # fallback: bracket of the first reading in the onset bin
        first = min((i for i in keep if t[i] >= bt[tau]), default=None)
        if first is not None:
            pos = keep.index(first)
            cands.append(0.5 * (t[keep[pos - 1]] + t[first]) if pos > 0
                         else t[first])
    return cands


def _shape(t, y, keep, bt, bm, ob, l0, sig, thr_sig):
    """Shape from post-onset binned medians. Returns a label or None."""
    post_bm = bm[ob:]
    post_bt = bt[ob:]
    if len(post_bm) < 3:
        return None
    k = min(3, len(post_bm))
    l_early = median(post_bm[:k])
    l_late = median(post_bm[-k:])
    l_peak = max(post_bm)
    peak_pos = post_bm.index(l_peak)
    sl = _slope(post_bt, post_bm)
    resid = [b - (post_bm[0] + sl * (x - post_bt[0]))
             for x, b in zip(post_bt, post_bm)]
    sig_r = max(0.015, _mad_sigma(resid))
    if (l_peak - l0 >= thr_sig and l_late - l0 < 0.6 * (l_peak - l0)
            and l_late < l_peak - thr_sig and peak_pos <= len(post_bm) - 3):
        # the elevation itself must be multi-reading, multi-day and
        # not a decaying restart transient
        run = [i for i in keep if t[i] >= bt[ob] - 1e-9]
        thr_run = l0 + max(0.5 * (l_peak - l0), 0.06)
        elev = []
        dips = 0
        for i in run:
            if y[i] > thr_run:
                elev.append(i)
            elif dips < 1 and elev:
                dips += 1
            elif elev:
                break
        if elev and len(elev) >= 5 and t[elev[-1]] - t[elev[0]] >= 2.5:
            h = len(elev) // 2
            if (median([y[i] for i in elev[h:]])
                    >= median([y[i] for i in elev[:h]]) - 0.08):
                return "spike_recovery"
    gain = l_late - l_early
    post_span = post_bt[-1] - post_bt[0] if len(post_bt) > 1 else 0.0
    # end slope: a rise that slows still rises at the end; a step is flat
    h = max(3, len(post_bm) // 2)
    end_sl = _slope(post_bt[-h:], post_bm[-h:])
    end_span = post_bt[-1] - post_bt[-h] if h > 1 else 0.0
    if (gain >= max(0.10, 3.5 * sig_r)
            or sl * post_span >= max(0.12, 4.0 * sig_r)
            or end_sl * end_span >= max(0.04, 2.0 * sig_r)):
        if l_late - l0 >= thr_sig:
            return "sustained_rise"
    if l_early - l0 >= thr_sig and l_late - l0 >= thr_sig:
        return "step_stable"
    if l_late - l0 >= thr_sig:
        return "sustained_rise"
    return None


def _spike_scan(t, y, keep, l_pre, sig, thr_sig):
    """Raw-reading scan for a short elevation that recovers: a global
    step/rise model misses it when the post span is long, and wide bins
    dilute a short bump. A restart transient is rejected by the
    non-decay test (its second half falls fast)."""
    thr_low = max(0.06, 2.0 * sig)
    thr_cross = max(0.05, 2.0 * sig)
    n = len(keep)
    s = 0
    while s < n:
        if y[keep[s]] <= l_pre + thr_cross:
            s += 1
            continue
        # collect the elevated run, allowing one dip
        e = s
        dips = 0
        while e < n:
            if y[keep[e]] > l_pre + thr_low:
                e += 1
            elif dips < 2 and e + 1 < n and y[keep[e + 1]] > l_pre + thr_low:
                dips += 1
                e += 1
            else:
                break
        run = keep[s:e]
        # trim to half-height: a recovered baseline sitting above the
        # low run threshold must not stretch the run
        peak_log = max(y[i] for i in run) if run else l_pre
        thr_half = l_pre + 0.5 * (peak_log - l_pre)
        hi = [i for i in run if y[i] > thr_half]
        if hi:
            run = run[run.index(hi[0]):run.index(hi[-1]) + 1]
        if len(run) >= 5 and t[run[-1]] - t[run[0]] >= 2.5:
            peak = max(y[i] for i in run)
            half = len(run) // 2
            first_half = median([y[i] for i in run[:half]]) if half else peak
            second_half = median([y[i] for i in run[half:]])
            after = [y[i] for i in keep[e:e + 5]]
            if (peak - l_pre >= thr_sig
                    and second_half >= first_half - 0.08
                    and len(after) >= 3
                    and median(after) <= l_pre + max(0.08, 2.5 * sig)):
                onset = 0.5 * (t[keep[s - 1]] + t[keep[s]]) if s > 0 else t[keep[s]]
                pre = [i for i in keep if t[i] < onset]
                post = [i for i in keep if t[i] >= onset]
                if (len(pre) >= 6 and pre and t[pre[-1]] - t[pre[0]] >= 10.0
                        and len(post) >= 7 and post
                        and t[post[-1]] - t[post[0]] >= 14.0):
                    return "spike_recovery", onset
        s = max(e, s + 1)
    return None


def _kink_onset(t, y, keep, bt, bm, bins_idx, sig, thr_sig, l0a=None):
    """Local slope-contrast kink: for a gradual rise the level crossing
    lags the true onset by weeks, but the slope changes at the onset.
    For each bin boundary, compare LSQ slopes of the bins in a window
    before vs after; the boundary with the largest contrast is the kink.
    Returns the bracket midpoint of the kink bin's first reading."""
    nb = len(bm)
    if nb < 8:
        return None
    span = bt[-1] - bt[0]
    w = max(14.0, 0.15 * span)
    best = None
    for k in range(3, nb - 3):
        pre = [(bt[j], bm[j]) for j in range(nb) if bt[k] - w <= bt[j] < bt[k]]
        post = [(bt[j], bm[j]) for j in range(nb) if bt[k] <= bt[j] <= bt[k] + w]
        if len(pre) < 3 or len(post) < 3:
            continue
        # the pre window must sit on the baseline, not in a dip whose
        # recovery would fake a slope change
        if l0a is not None and abs(median([p[1] for p in pre]) - l0a) > max(0.08, 2.5 * sig):
            continue
        s_pre = _slope([p[0] for p in pre], [p[1] for p in pre])
        s_post = _slope([p[0] for p in post], [p[1] for p in post])
        if s_post < 0.003:
            continue
        contrast = s_post - s_pre
        if contrast < 0.003:
            continue
        if best is None or contrast > best[0]:
            best = (contrast, k)
    if best is None:
        return None
    k = best[1]
    first = bins_idx[k][0]
    pos = keep.index(first)
    return 0.5 * (t[keep[pos - 1]] + t[first]) if pos > 0 else t[first]


def classify(t, v):
    y = [math.log10(max(x, 1e-12)) for x in v]
    act = _floor_active(t, y)
    # Rule A: fewer than 15 active readings (glitches count as active).
    if len(act) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitch timestamps count).
    if t[act[-1]] - t[act[0]] < 14.0:
        return "insufficient_data", None
    keep, _gl = _deglitch(act, y)
    if len(keep) < 15:
        return "insufficient_data", None
    bt, bm, _bins_idx = _bins(t, y, keep)
    nb = len(bm)
    if nb < 4:
        return "no_change", None
    diffs = [bm[j + 1] - bm[j] for j in range(nb - 1)]
    sig = max(0.015, _mad_sigma(diffs) / 1.4142)
    thr_sig = max(0.06, 3.0 * sig)
    thr_low = max(0.04, 1.5 * sig)
    models, loss0, pen = _fit_models(bt, bm, sig, thr_sig)
    # anchor baseline: median of bins in the first quarter of the span,
    # one-sided trimmed (a restart-transient bin must not lift it)
    span = t[keep[-1]] - t[keep[0]]
    anchor = [bm[j] for j in range(nb) if bt[j] <= t[keep[0]] + 0.25 * span]
    l0a = median(anchor) if anchor else bm[0]
    if len(anchor) >= 3:
        med = median(anchor)
        trimmed = [x for x in anchor if x <= med + 0.10]
        if trimmed:
            l0a = median(trimmed)
    # a change model must beat flat by a clear margin
    margin = max(0.10, pen)
    for loss, kind, tau, l0, extra in models:
        if kind == "flat":
            continue
        if loss >= loss0 - margin:
            continue
        cands = _refine_onset(t, y, keep, bt, bm, tau, l0a, sig, thr_sig)
        if kind == "rise":
            kink = _kink_onset(t, y, keep, bt, bm, _bins_idx, sig, thr_sig, l0a)
            if kink is not None:
                if not cands or abs(cands[0] - kink) > 7.0:
                    cands = [kink] + cands
                elif kink not in cands:
                    cands = cands + [kink]
        for onset in cands:
            pre = [i for i in keep if t[i] < onset]
            post = [i for i in keep if t[i] >= onset]
            if (len(pre) < 6 or (pre and t[pre[-1]] - t[pre[0]] < 10.0)
                    or len(post) < 7
                    or (post and t[post[-1]] - t[post[0]] < 14.0)):
                continue
            ob = next((j for j in range(nb) if bt[j] >= onset - 1e-9), nb - 1)
            l0s = median(bm[:ob]) if ob >= 2 else bm[0]
            lab = _shape(t, y, keep, bt, bm, ob, l0s, sig, thr_sig)
            if lab is not None:
                return lab, onset
    sp = _spike_scan(t, y, keep, l0a, sig, thr_sig)
    if sp is not None:
        return sp
    return _tail_or_nochange(t, y, act, keep, sig, thr_sig)


def _tail_or_nochange(t, y, act, keep, sig, thr_sig):
    """Rule C: clear upward departure only at the very end, 2-5 elevated
    active readings (glitches excluded), last_active - midpoint < 7 days.
    A restart transient, a return to an earlier high regime, or a lone
    glitch does not trigger C. Otherwise no_change."""
    if len(keep) < 7:
        return "no_change", None
    yk = [y[i] for i in keep]
    tk = [t[i] for i in keep]
    base = median(yk[:-5]) if len(yk) > 5 else median(yk)
    last5 = yk[-5:]
    elev = [j for j, v in enumerate(last5) if v > base + thr_sig]
    if not (2 <= len(elev) <= 5) or (len(yk) - 1) not in [len(yk) - 5 + j for j in elev]:
        return "no_change", None
    first_tail_pos = len(yk) - 5 + elev[0]
    if first_tail_pos == 0:
        return "no_change", None
    last_pre_t = tk[first_tail_pos - 1]
    first_tail_t = tk[first_tail_pos]
    mid = 0.5 * (last_pre_t + first_tail_t)
    if t[act[-1]] - mid >= 7.0:
        return "no_change", None
    tail_vals = yk[first_tail_pos:]
    tail_med = median(tail_vals)
    # restart transient: tail decays substantially back toward baseline
    if tail_vals[-1] <= base + thr_sig and tail_vals[0] - tail_vals[-1] >= 0.10:
        return "no_change", None
    # return to an earlier high regime: a sustained (>=6 readings,
    # >=7 days) earlier stretch at the tail level, with lower readings
    # between it and the tail
    for w in range(0, first_tail_pos - 5):
        win = yk[w:w + 6]
        if tk[w + 5] - tk[w] < 7.0:
            continue
        if abs(median(win) - tail_med) > max(0.05, 2.0 * sig):
            continue
        between = yk[w + 6:first_tail_pos]
        if between and median(between) < tail_med - thr_sig:
            return "no_change", None
    return "insufficient_data", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.isfile(in_dir):
        paths = [in_dir]
        in_dir = os.path.dirname(in_dir) or "."
    else:
        paths = sorted(os.path.join(in_dir, f) for f in os.listdir(in_dir)
                       if f.endswith(".in"))
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
        label, onset = classify(ts, vs)
        stem = os.path.splitext(os.path.basename(path))[0]
        out = {"label": label,
               "onset_time": None if onset is None else round(float(onset), 4)}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
