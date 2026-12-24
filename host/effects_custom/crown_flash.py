"""Crown Flash: one huge curved horn of light that strains, leaps across the sky and rings like a struck spring."""
import threading

import numpy as np

NAME = "Crown Flash"
DESCRIPTION = ("One huge curved horn of light with a white-hot back stands in the forest and bends like a drawn bow while sparks race to its root. "
               "Then it leaps to a new side, swings past its mark and rings; now and then it opens into one tall arch, and once in five minutes three arches cross and stand as a crown.")
DEFAULTS = {"speed": 1.0, "tension": 0.5, "ring": 0.5, "width": 0.5, "charge": 0.6}

# four storms: outer and inner colour of the horn, two tones of sky, sky set alight, and the white of its back.
# Neighbours mix without grey, and the colour only steps to a neighbour.
OUTER = np.array([[0.00, 0.74, 0.86], [0.00, 0.36, 1.00], [1.00, 0.00, 0.42], [1.00, 0.24, 0.00]])
INNER = np.array([[0.04, 0.16, 1.00], [0.34, 0.00, 1.00], [1.00, 0.20, 0.00], [1.00, 0.00, 0.34]])
SKY = np.array([[0.240, 0.000, 0.085], [0.240, 0.000, 0.040], [0.012, 0.030, 0.270], [0.060, 0.000, 0.260]])
SKY2 = np.array([[0.230, 0.000, 0.130], [0.250, 0.006, 0.000], [0.060, 0.000, 0.270], [0.010, 0.030, 0.270]])
HOT = np.array([[1.00, 0.00, 0.30], [1.00, 0.09, 0.02], [0.04, 0.32, 1.00], [0.42, 0.00, 1.00]])
WHITE = np.array([[0.88, 0.99, 1.00], [0.86, 0.95, 1.00], [1.00, 0.95, 0.90], [1.00, 0.93, 0.78]])

EPOCH = 300.0                              # one seeded script of leaps
PIVOT = np.array([0.08, -0.32, -0.40])     # the root: on the ground in the heart of the forest
THICK, BROAD, TWIST = 0.26, 0.75, 0.65     # half sizes of the horn at its root, and how it curls seen from above
SLIM = 0.34                                # BROAD of each arch while three of them stand as a crown
LAG = 0.24                                 # seconds per unit: far parts follow late, so it whips
CROSS = 0.92                               # seconds from release to the first crossing of the mark
SWING = 1.90                               # period of the ringing
PITCH = 0.62                               # wire length between sparks
LAGS = np.linspace(0.0, 2.4, 25)

DT, KEEP, EXPOSE = 0.05, 24, 0.14          # grid of the exposure, steps kept, its time constant
SMEAR = 0.06                               # width added to a moving edge, so its steps join up

_geo, _scripts, _local = {}, {}, threading.local()


def _ss(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# ---------------------------------------------------------------- the wires
def _geometry(X, ctx):
    ids = getattr(ctx, "controller_ids", None) if ctx is not None else None
    idx = getattr(ctx, "led_indices", None) if ctx is not None else None
    key = (X.shape, hash(X.tobytes()), ids is None or len(ids), idx is None or hash(np.asarray(idx).tobytes()))
    g = _geo.get(key)
    if g is not None:
        return g
    from scipy.spatial import cKDTree
    n = len(X)
    if ids is not None and idx is not None and len(ids) == n and len(idx) == n:
        _, c = np.unique(np.asarray(ids).astype(str), return_inverse=True)
        order = np.lexsort((np.asarray(idx), c))
    else:
        c, order = np.zeros(n, int), np.arange(n)
    P = X[order].astype(np.float64)
    step = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1)]
    cut = (step > 0.1) | np.r_[True, np.diff(c[order]) != 0]
    step[cut] = 0.0
    arc = np.cumsum(step)
    last = np.r_[cut[1:], True]
    # distance to the pivot, smoothed along the wire: sparks run toward its minima
    d = np.linalg.norm(P - PIVOT, axis=1)
    ds = d.copy()
    for _ in range(12):
        a, b = np.r_[ds[:1], ds[:-1]], np.r_[ds[1:], ds[-1:]]
        ds = np.where(cut | last, ds, 0.25 * a + 0.5 * ds + 0.25 * b)
    slope = np.r_[np.diff(ds), 0.0]
    slope[last] = np.r_[0.0, slope[:-1]][last]
    down = slope < 0
    seg = np.cumsum(cut | np.r_[True, down[1:] != down[:-1]]) - 1
    lo = np.full(seg[-1] + 1, np.inf); hi = np.full(seg[-1] + 1, -np.inf)
    np.minimum.at(lo, seg, arc); np.maximum.at(hi, seg, arc)
    rng = np.random.default_rng(71)
    g = {k: np.empty(n) for k in ("q", "d", "arc", "h")}
    g["q"][order] = np.where(down, hi[seg] - arc, arc - lo[seg])      # wire distance to the sink
    g["d"][order] = d; g["arc"][order] = arc
    g["h"][order] = rng.random(seg[-1] + 1)[seg]
    g["tw"] = rng.random((n, 3))
    P = X.astype(np.float64)
    near = cKDTree(P).query_ball_point(P, 0.07, return_length=True)
    g["thin"] = np.clip((16.0 / near), 0.42, 1.0)                     # dense panels glare: hold them back
    g["x"], g["y"], g["z"] = (P - PIVOT).T
    g["r"] = np.hypot(g["x"], g["z"])
    r = np.minimum(g["r"] / LAGS[1], len(LAGS) - 1.001)
    g["i"] = r.astype(int); g["f"] = r - g["i"]
    g["P"], g["key"] = P, key
    if len(_geo) > 3:
        _geo.clear()
    _geo[key] = g
    return g


# ---------------------------------------------------------------- the script of leaps
HORN = np.array([2.25, 0.50, 0.0])         # curl (how far the arc runs, radians), rise, arch (0 horn, 1 the full arch)
ARCH = np.array([3.30, 0.56, 1.0])


def _first(k):
    return np.random.default_rng([911, k % 1000003]).uniform(0, 2 * np.pi)


def _script(k, tension):
    """Leaps of one epoch. Rows: time, strain, size, pose after it (azimuth, curl, rise, arch), when its ghost leaves (0: at once), storm."""
    key = (k, round(tension, 3))
    out = _scripts.get(key)
    if out is not None:
        return out
    r = np.random.default_rng([4177, k % 1000003])
    first = az = _first(k)
    ev = []
    sgn = lambda: r.choice([-1.0, 1.0])
    pose = lambda a, form=HORN, rise=0.0: np.r_[a, form + [0, rise, 0]]
    t = 0.0
    stops = [(r.uniform(44, 54), "arch"), (r.uniform(100, 112), "arch"), (r.uniform(158, 170), "arch"), (r.uniform(212, 222), "crown"), (r.uniform(266, 272), "arch")]
    for stop, kind in stops + [(EPOCH - 4.0, "end")]:
        while True:
            gap = r.uniform(5.8, 8.6) * (0.75 + 0.5 * tension)
            if t + gap > (stop - 5.0 if kind == "end" else stop):
                break
            if r.random() < 0.4:                          # the twitch that gives it away
                az += sgn() * r.uniform(0.35, 0.5)
                ev.append((t + gap - r.uniform(2.6, 3.2), 1.6, 0.3, pose(az), 0.0))
            t += gap
            az += sgn() * r.uniform(1.8, 2.7)
            ev.append((t, 0.85 * gap, 1.0, pose(az, rise=r.uniform(-0.06, 0.06)), 0.0))
        t = stop if kind == "end" else t + gap                # an arch or a crown comes in the rhythm of the leaps
        if kind == "arch":
            az += sgn() * 1.2
            ev.append((t, 0.85 * gap, 1.0, pose(az, ARCH), 0.0))
            t += r.uniform(8.0, 9.5)
            az += sgn() * r.uniform(0.7, 1.2)
            ev.append((t, 6.0, 1.0, pose(az), 0.0))
        elif kind == "crown":                             # three arches, each a sixth of a turn on; the ones it leaves stay
            s, leave = sgn(), t + 14.0
            for j in range(3):
                az += s * np.pi / 3
                ev.append((t + 3.0 * j, 1.4 if j else 4.5, 0.8, pose(az, ARCH), leave if j else 0.0))
            t = leave + 4.5
            az += s * 1.4
            ev.append((t, 2.0, 1.0, pose(az), 0.0))
        else:
            turn = (_first(k + 1) - az + np.pi) % (2 * np.pi) - np.pi
            az += turn - 2 * np.pi * np.sign(turn) * (abs(turn) < 1.0)
            ev.append((t, 4.5, 1.0, pose(az), 0.0))
    ev.sort(key=lambda e: e[0])
    n = len(ev)
    walk = np.array([1, 2, 3, 2, 1, 0, 1])[np.arange(n + 1) * 6 // n]
    out = (np.array([e[0] for e in ev]) + k * EPOCH, np.array([e[1] for e in ev]), np.array([e[2] for e in ev]),
           np.stack([pose(first)] + [e[3] for e in ev]), np.array([e[4] + k * EPOCH * (e[4] > 0) for e in ev]), walk)
    if len(_scripts) > 24:
        _scripts.clear()
    _scripts[key] = out
    return out


def _events(t, tension):
    """The epoch before and this one, joined, so that ringing crosses the border."""
    k = int(np.floor(t / EPOCH))
    a, b = _script(k - 1, tension), _script(k, tension)
    pb = b[3] + [a[3][-1, 0] - b[3][0, 0], 0, 0, 0]               # the same azimuth, turns apart
    join = lambda i: np.concatenate([a[i], b[i]])
    return join(0), join(1), join(2), np.concatenate([a[3], pb[1:]]), join(4), np.concatenate([a[5], b[5][1:]])


def _step(tau, ring):
    """0 before release, a hard start, one crossing, then a damped swing about 1."""
    amp, damp, w = 0.18 + 0.62 * ring, 0.95 - 0.8 * ring, 2 * np.pi / SWING
    u = np.clip(tau / CROSS, 0, 1); v0, v1 = 0.45, amp * w * CROSS
    go = v0 * (u ** 3 - 2 * u * u + u) + (3 * u * u - 2 * u ** 3) + v1 * (u ** 3 - u * u)
    s = np.maximum(tau - CROSS, 0)
    return go + amp * np.exp(-damp * s) * np.sin(w * s)


def _pose(tt, E, tension, ring):
    T, S, B, pose = E[:4]
    tau = tt[:, None] - T[None]
    D = np.diff(pose, axis=0)
    p = pose[0] + _step(tau, ring) @ D
    # strain: drawn back and bowed down before the leap, shaking near the end. In flight it springs straight, then the curl rings too.
    x = np.clip(1 + tau / S, 0, 1)
    pull = np.where(tau < 0, 0.6 * _ss(x) + 0.4 * x ** 3, 1 - _ss(tau / (0.8 * CROSS)))
    shake = np.clip(1 + tau / 1.7, 0, 1) ** 2 * (1 - _ss(tau / 0.4)) * np.sin(2 * np.pi * 2.3 * tau)
    s = np.maximum(tau - CROSS, 0)
    whip = -0.60 * np.sin(np.pi * np.clip(tau / CROSS, 0, 1)) + 0.75 * ring * np.exp(-(1.1 - 0.7 * ring) * s) * np.sin(2 * np.pi / SWING * s)
    force = B ** 0.5
    p[:, 0] += (pull * -0.85 * (0.5 + tension) + shake * 0.060) @ (np.sign(D[:, 0]) * force)
    p[:, 1] += (pull * 0.45 * (0.5 + tension) + whip + shake * 0.03) @ force
    p[:, 2] += (pull * 0.02 - 0.12 * whip) @ force
    p[:, 0] += 2 * np.pi * tt / 420.0 + 0.18 * np.sin(0.55 * tt)
    p[:, 1] = np.clip(p[:, 1] + 0.14 * np.sin(0.83 * tt), 1.3, 3.6)
    p[:, 2] = np.clip(p[:, 2] + 0.02 * np.sin(0.41 * tt), 0.36, 0.70)
    p[:, 3] = np.clip(p[:, 3], 0.0, 1.05)
    return p


def _horn(g, p, size=1.0, broad=BROAD):
    """Signed distance to the horn (negative inside), place across it (-1 faces inward, 1 outward), place along it. p: the pose at each lag."""
    i, f = g["i"], g["f"]
    c = np.vstack([np.cos(p[:, 0]), np.sin(p[:, 0]), p[:, 1:].T])
    ca, sa, curl, rise, arch = c[:, i] * (1 - f) + c[:, i + 1] * f if len(p) > 1 else c
    ct, st = np.cos(TWIST * g["r"]), np.sin(TWIST * g["r"])
    ca, sa = ca * ct - sa * st, sa * ct + ca * st
    a, b = g["x"] * ca + g["z"] * sa, g["z"] * ca - g["x"] * sa
    wide = 0.58 + 0.08 * arch                             # half span of the arc
    x, y = a / wide - (1 - arch), np.maximum(g["y"], 0) / rise
    along = np.arctan2(y, -x) / curl
    taper = arch + (1 - arch) * np.sqrt(np.clip(1 - along, 0, 1))
    thick = THICK * size * (1 - 0.25 * arch) * np.maximum(taper, 0.02)
    out = (np.hypot(x, y) - 1) * np.sqrt(wide * rise)
    core = np.hypot(out, b * THICK / (broad * (0.4 + 0.6 * taper)))
    return core - thick + 0.8 * np.maximum(along - 1, 0), out / np.maximum(core, 0.35 * thick), along


# ---------------------------------------------------------------- the light
def _picture(g, t, tension, ring, width, charge):
    """The colours of the instant t."""
    E = _events(t, tension)
    T, S, B, _, leave, storm = E
    lag, size = LAG * LAGS, 0.75 + 0.5 * width
    now = int(np.searchsorted(T, t, "right"))              # number of leaps already made
    crown = [(e, _ss((t - T[e]) / 1.5) * (1 - _ss((t - leave[e]) / 2.4))) for e in range(max(now - 8, 0), now) if leave[e] and t < leave[e] + 2.4]
    broad = BROAD + (SLIM - BROAD) * max([c for _, c in crown], default=0.0)
    s, side, along = _horn(g, _pose(t - lag, E, tension, ring), size, broad)
    v = np.abs(_horn(g, _pose(t + 0.03 - lag, E, tension, ring), size, broad)[0] - _horn(g, _pose(t - 0.03 - lag, E, tension, ring), size, broad)[0]) / 0.06
    ahead = [(e, 1 + (t - T[e]) / S[e]) for e in (now, now + 1) if e < len(T) and T[e] - t < S[e]]
    tau = t - T[now - 1]
    load = max([x * B[e] ** 0.5 for e, x in ahead] + [1 - _ss(tau / 0.6)])

    # the ghost: the horn as it stood before the leap. It thins away in its own colour, or stays to build the crown.
    ghost = np.zeros(len(s))
    if tau < 2.7:
        old = _horn(g, _pose(np.array([T[now - 1] - 0.02]), E, tension, ring), size)[0]
        ghost = np.exp(-(old / 0.05) ** 2) * _ss(tau / 0.4) * (1 - _ss((tau - 0.5) / 2.2)) * B[now - 1]
    here = _pose(np.array([t]), E, tension, ring)
    for e, c in crown:                                     # at the end the crown closes like a fan
        old = _pose(np.array([T[e] - 0.02]), E, tension, ring)
        old[:, 1:] = here[:, 1:]
        old[:, 0] += (here[0, 0] - old[0, 0]) * _ss((t - leave[e]) / 2.2)
        s2, side2, along2 = _horn(g, old, size, SLIM)
        s2 += 0.3 * (1 - c)
        m = s2 < s
        s, side, along, v = np.where(m, s2, s), np.where(m, side2, side), np.where(m, along2, along), np.where(m, 0, v)

    # the horn: a white-hot back, and inside it light that runs from the root to the tip. A moving edge is wider, so it stays bright.
    wid = np.hypot(0.036 + 0.018 * width, SMEAR * v)
    inside = 1.0 / (1.0 + np.exp(np.clip(4.0 * s / wid, -40, 40)))
    back = np.exp(-(s / wid) ** 2) * _ss((side - 0.25) / 0.5)
    stream = 0.5 + 0.5 * np.sin(9.0 * along - 3.4 * t + 0.9 * np.sin(6.28 * g["h"]))
    glow = inside * (0.32 + 0.20 * _ss((side + 1) / 2) + 0.48 * stream ** 2)
    ghost *= 1 - inside

    # charge: sparks run down every wire to the root, crowd and hurry, and the horn goes when they arrive
    spark = np.zeros(len(s))
    for e, x in ahead:
        run = S[e] * (0.14 * x + 0.13 * x ** 3); vel = 0.14 + 0.39 * x * x
        ph = (g["q"] + run) / PITCH + g["h"] + 0.37 * e
        z = (ph - np.floor(ph)) * PITCH                    # 0 at the head, grows up the wire behind it
        head = 0.02 + 0.14 * vel
        z = np.where(z > PITCH - head, _ss((z - PITCH + head) / head), np.exp(-z / (0.04 + 0.12 * vel)))
        some = _ss((0.25 + 0.95 * x * x - g["h"] * 7.3 % 1.0) / 0.25)
        spark = np.maximum(spark, z * some * _ss(3 * x) * (0.45 + 0.55 * x) * B[e] ** 0.5)
    # release: the same sparks are thrown back out along the wires
    for e in range(max(now - 2, 0), now):
        out = t - T[e]
        if out < 3.8:
            z = (1.15 * (out - 0.55) - g["d"]) / 0.40
            wave = np.where(z > 0, np.exp(-np.maximum(z, 0) / 0.8), _ss(1 + z))
            ph = (g["q"] - 1.25 * out) / PITCH + g["h"]
            comb = 0.25 + 0.75 * (0.5 + 0.5 * np.cos(2 * np.pi * ph)) ** 2
            spark = np.maximum(spark, B[e] * wave * comb * (1 - _ss((out - 1.8) / 2.0)))
    spark = np.maximum(spark, np.exp(-(g["d"] / 0.20) ** 2) * load ** 3)

    # ice crystals in the horn turn and catch the light one at a time
    tw = np.maximum(np.sin(2 * np.pi * (g["tw"][:, 0] + t * (0.10 + 0.14 * g["tw"][:, 1]))), 0) ** 10 * (g["tw"][:, 2] < 0.3)

    # the horn flies in its own colour, and when it lands the next one floods out from the root
    w = _ss((tau - 0.8 * CROSS - 0.6 * g["d"]) / 1.2)[:, None]
    outer, inner, sky, sky2, hot, heat = (c[storm[now - 1]] * (1 - w) + c[storm[now]] * w for c in (OUTER, INNER, SKY, SKY2, HOT, WHITE))
    P = g["P"]
    c1 = 0.5 + 0.5 * np.sin(2.3 * P[:, 0] + 1.7 * P[:, 1] + 0.31 * t + 1.6 * np.sin(1.9 * P[:, 2] - 0.23 * t))
    fine = np.sin(9.0 * g["arc"] - 1.3 * t + 6.28 * g["h"])
    rgb = (sky + (sky2 - sky) * c1[:, None]) * ((0.92 + 0.14 * fine) * (0.55 + 0.45 * g["thin"]))[:, None]
    # one light takes the place of the other by way of dark, never by mixing: no grey
    lay = lambda under, c, a: under * (1 - _ss(1.7 * a))[:, None] + c * (a * _ss(1.7 * a))[:, None]
    rgb = lay(rgb, INNER[storm[now - 1]], np.clip(1.4 * ghost, 0, 1) * g["thin"])
    fire = np.clip(2.0 * charge * spark * (1 - inside), 0, 1) * g["thin"]
    rgb = lay(rgb, hot, fire)
    tone = _ss((side + 0.75) / 0.9)[:, None]
    rgb = rgb * (1 - _ss(inside / 0.4))[:, None] + (inner + (outer - inner) * tone) * (glow * g["thin"] * _ss(inside / 0.4))[:, None]
    # the back is pure strong colour while it flies and burns white as it slows, so every turn of the swing flares
    calm = 0.06 + 0.94 / (1.0 + (v / 0.60) ** 4)
    a = np.clip(back * g["thin"], 0, 1)
    flare = _ss(a / 0.5)[:, None]
    rgb = rgb * (1 - flare) + outer * flare
    white = np.clip(np.maximum(_ss((a - 0.28) / 0.55) * calm, 0.8 * tw * inside * g["thin"]), 0, 1)[:, None]
    return np.clip(rgb * (1 - white) + heat * white, 0, 1)


def _exposure(g, t, p, tc):
    """Mean of the last second of pictures, quick to rise and slower to fade: motion is smooth and leaves a tail."""
    key, _frames = (g["key"], p), _local.__dict__
    if _frames.get("key") != key:
        _frames.update(key=key, buf=np.zeros((KEEP, len(g["d"]) * 3), np.float32), tag=np.full(KEEP, -10 ** 12, np.int64))
    buf, tag = _frames["buf"], _frames["tag"]
    j = int(np.floor(t / DT)); js = np.arange(j - KEEP + 1, j + 1); slot = js % KEEP
    for a, b in zip(js, slot):
        if tag[b] != a:
            buf[b] = _picture(g, a * DT, *p).ravel(); tag[b] = a
    age = np.maximum(t - js * DT, 0.0)
    k = age * np.exp(-age / tc)
    w = np.zeros(KEEP, np.float32); w[slot] = k / k.sum()
    return (w @ buf).reshape(-1, 3)


def render(xyz, t, params, ctx=None):
    f32 = bool(params.get("_float32"))
    X = np.asarray(xyz, np.float32).reshape(-1, 3)
    n = len(X)
    if n == 0:
        return np.zeros((0, 3), np.float32 if f32 else np.uint8)
    g = _geometry(np.nan_to_num(X), ctx)
    par = lambda k: float(np.clip(params.get(k, DEFAULTS[k]), 0.0, 1.0))
    speed = float(params.get("speed", 1.0))
    t = float(t) * speed + 20.0
    rgb = _exposure(g, t, tuple(par(k) for k in ("tension", "ring", "width", "charge")), EXPOSE * min(max(speed, 0.6), 1.8)) * 255.0
    rgb = np.minimum(rgb, 255.0)
    return rgb if f32 else np.round(rgb).astype(np.uint8)
