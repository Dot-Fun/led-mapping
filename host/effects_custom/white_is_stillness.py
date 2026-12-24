"""White Is Stillness: one body of light seen at three moments at once.

A heavy globe swings through the forest like the bob of a pendulum. It is drawn three times, now, a breath ago and the
breath before, in three neighbouring inks. Where the three agree the light is white, so white is the measure of stillness:
in flight the globe is a comet of colour round a small white heart, and as it lands and rocks to rest the three slide
into one white sun. That sun then opens. One crest runs out along every wire and leaves new colours behind it.
Each wire the globe passes throws two sparks that obey the same law: coloured while they run, a white pearl when they stop.
"""
import itertools
import zlib

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

NAME = "White Is Stillness"
DESCRIPTION = ("One globe of light swings through the forest and you see it at three moments at once, torn into colour. "
               "When it stops, the three close into one white sun, which opens and turns the whole place a new colour.")
DEFAULTS = {"speed": 1.0, "delay": 0.5, "size": 0.5, "beads": 0.5}

TAU = 2 * np.pi
# For each palette the globe now, a breath ago, the breath before, and the two hues of the ground it moves in.
PALETTES = np.array([
    [[1.00, 0.34, 0.00], [1.00, 0.10, 0.06], [1.00, 0.01, 0.30], [0.000, 0.040, 0.300], [0.065, 0.000, 0.280]],   # amber, coral, rose in blue
    [[0.00, 0.72, 0.88], [0.00, 0.34, 1.00], [0.24, 0.05, 1.00], [0.240, 0.000, 0.040], [0.230, 0.018, 0.000]],   # aqua, azure, violet in crimson
    [[1.00, 0.02, 0.50], [0.82, 0.00, 1.00], [0.30, 0.06, 1.00], [0.000, 0.105, 0.290], [0.000, 0.160, 0.200]],   # pink, orchid, violet in sea blue
    [[0.00, 0.85, 0.42], [0.00, 0.62, 0.80], [0.00, 0.25, 1.00], [0.210, 0.000, 0.110], [0.130, 0.000, 0.210]],   # jade, aqua, azure in plum
])
WHITE = np.array([1.0, 0.82, 0.56])
MOVES, EPOCH, REST = 13, 132.0, 5.0    # moves in one epoch, its length, and the longer rest that ends it
STOP = 6.6      # seconds from the start of a move until the sun opens
_cache = {}


def _smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _response(step=0.01, length=14.0):
    """How a heavy hanging body follows a hand: it leans back, lags, overshoots, and rocks to rest. Place and pace."""
    w, z, x, v, out = 1.40, 0.22, 0.0, 0.0, []
    for i in range(int(length / step)):
        s = i * step
        u = min(s / 6.5, 1.0)
        hand = u ** 3 * (10 - 15 * u + 6 * u * u) - 0.05 * np.sin(np.pi * min(s / 1.7, 1.0)) ** 2
        v += (w * w * (hand - x) - 2 * z * w * v) * step
        x += v * step
        out.append(x)
    s = np.arange(len(out)) * step
    x = 1 + (np.array(out) - 1) * (1 - _smooth((s - 9.5) / 4))
    x[0], x[-1] = 0.0, 1.0
    v = np.gradient(x, step)
    v[0] = v[-1] = 0.0
    return s, x, v


_S, _X, _V = _response()


def _build(X, ctx):
    n = len(X)
    ids = getattr(ctx, "controller_ids", None) if ctx is not None else None
    li = getattr(ctx, "led_indices", None) if ctx is not None else None
    c = np.unique(np.asarray(ids).astype(str), return_inverse=True)[1] if ids is not None and len(ids) == n else np.zeros(n, int)
    k = np.asarray(li) if li is not None and len(li) == n else np.arange(n)
    o = np.lexsort((k, c))
    P = X[o]
    gap = (np.linalg.norm(np.diff(P, axis=0), axis=1) > 0.1) | (np.diff(c[o]) != 0)
    starts = np.r_[0, np.flatnonzero(gap) + 1]
    # Legs: every run is cut at its high points, so that a leg is one side of a hanging strand. Leg 0 is no leg.
    leg, s, mid = np.zeros(n, int), np.zeros(n), [np.full(3, 1e3)]
    for a, b in zip(starts, np.r_[starts[1:], n]):
        if b - a < 9:
            continue
        ys = np.convolve(np.pad(P[a:b, 1], 3, mode="edge"), np.ones(7) / 7, "valid")
        cuts = [0, *find_peaks(ys, prominence=0.08, distance=14)[0], b - a]
        for u, v in itertools.pairwise(cuts):
            e = np.linspace(u, v, max(1, round((v - u) / 52)) + 1).round().astype(int)
            for g, h in itertools.pairwise(e):
                if h - g < 16:
                    continue
                w = o[a + g:a + h]
                leg[w] = len(mid)
                s[w] = np.arange(h - g)
                mid.append(X[w].mean(0))
    tree = cKDTree(X)
    near = np.array([len(q) for q in tree.query_ball_point(X, 0.12)], float)
    crowd = np.bincount(leg, near, len(mid)) / np.maximum(np.bincount(leg, minlength=len(mid)), 1)
    calm = np.clip(1.4 * np.median(crowd[1:]) / np.maximum(crowd, 1), 0.0, 1.0) if len(mid) > 1 else np.zeros(1)
    calm[calm < 0.45] = 0.0                     # no sparks where the wires are too close to follow
    calm[0] = 0.0
    # Where a swing may end: for each heading the far dense place, joined in one smooth closed curve.
    d0 = np.array([len(q) for q in tree.query_ball_point(X, 0.28)], float)
    main = X[d0 > np.median(d0) * 0.6] if n > 1 else X
    heart = np.median(main if len(main) else X, axis=0) + [0.17, 0.05, -0.27]
    H = 48
    th = np.arange(H) * TAU / H
    A, R, Y = np.meshgrid(th, np.linspace(0.42, 0.94, 14), np.linspace(-0.12, 0.22, 6), indexing="ij")
    Q = np.stack([heart[0] + R * np.sin(A), heart[1] + Y, heart[2] + R * np.cos(A)], -1)
    cnt = np.array([len(q) for q in tree.query_ball_point(Q.reshape(-1, 3), 0.27)], float).reshape(A.shape)
    score = np.minimum(cnt, 260.0) ** 1.5 * R
    w = (score / max(score.max(), 1.0)) ** 8 + 1e-9
    r = (w * R).sum((1, 2)) / w.sum((1, 2))
    yy = (w * Y).sum((1, 2)) / w.sum((1, 2)) + 0.09
    r, yy = (np.fft.irfft(np.where(np.arange(H // 2 + 1) < 7, np.fft.rfft(v), 0), H) for v in (r, yy))
    E = np.stack([heart[0] + r * np.sin(th), heart[1] + yy, heart[2] + r * np.cos(th)], -1)
    full = np.array([len(q) for q in tree.query_ball_point(E, 0.24)], float)
    far = np.linalg.norm(E - np.roll(E, H // 2, 0), axis=1)
    best = th[int(np.argmax(np.minimum(full, 160) * np.minimum(far, 1.2)))]

    def snap(q):                                # move a stop to the middle of the lights that are really there
        for _ in range(4):
            i = tree.query_ball_point(q, 0.22)
            q = X[i].mean(0) if len(i) else np.array(q, float)
        return q
    side = np.array([snap(q) for q in ([-0.18, -0.03, 0.96], [-0.96, 0.27, 1.38], [-0.52, 0.22, 2.54], [-0.96, 0.27, 1.38])])
    return {"X": X.copy(), "leg": leg, "s": s, "mid": np.array(mid), "calm": calm, "th": th, "E": E, "best": best, "side": side, "plucks": {},
                "order": np.argsort(leg, kind="stable"), "floor": _smooth((np.percentile(X[:, 1], 12) + 0.04 - X[:, 1]) / 0.12),
                "dim": np.clip(1.6 * np.median(near) / np.maximum(near, 1), 0.86, 1.0)}


def _geo(X, ctx):
    li = getattr(ctx, "led_indices", None) if ctx is not None else None
    ids = getattr(ctx, "controller_ids", None) if ctx is not None else None
    key = (X.shape, zlib.crc32(X.tobytes()), 0 if li is None else zlib.crc32(np.asarray(li).tobytes()),
           0 if ids is None else hash(tuple(ids)))
    g = _cache.get(key)
    if g is None:
        _cache.clear()
        g = _cache[key] = _build(X, ctx)
    return g


def _hash(j):
    return np.mod(np.sin(j * 12.9898 + 4.1) * 43758.5453, 1.0)


def _start(k):
    """When move k begins. No two moves of an epoch are equally long."""
    e = np.floor(k / MOVES)
    w = 0.82 + 0.36 * _hash(np.arange(MOVES) + 31.0 * np.mod(e, 1000))
    return e * EPOCH + (EPOCH - REST) * w[:int(k - e * MOVES)].sum() / w.sum()


def _move(t):
    """The number of the move that is under way."""
    k = np.floor(t / EPOCH) * MOVES
    e = k + MOVES
    while k + 1 < e and _start(k + 1) <= t:
        k += 1
    return k


def _stop(G, k):
    """Rest point k. The line of the swing turns half round in each epoch."""
    e, i = np.floor(k / MOVES), np.mod(k, MOVES)
    way = 1.0 if np.mod(e, 2) else -1.0
    a = G["best"] + np.pi * np.mod(i, 2) + way * np.pi * i / MOVES + (0.5 * (_hash(k) - 0.5) if i else 0.0)
    return np.array([np.interp(np.mod(a, TAU), G["th"], G["E"][:, q], period=TAU) for q in range(3)])


def _side(G, k):
    return G["side"][int(np.mod(k, 4))]


def _where(G, stop, k, t):
    """Place of the globe at the times t, all near move k: the sum of the last moves, each still rocking to rest."""
    t = np.atleast_1d(t)
    p = stop(G, k - 3)
    x, v = np.tile(p, (len(t), 1)), np.zeros((len(t), 3))
    for q in (k - 3, k - 2, k - 1, k, k + 1):
        nxt, age = stop(G, q + 1), t - _start(q)
        x += (nxt - p) * np.interp(age, _S, _X)[:, None]
        v += (nxt - p) * np.interp(age, _S, _V)[:, None]
        p = nxt
    fast = (v ** 2).sum(1)
    x[:, 1] -= 0.18 * fast / (fast + 0.15)      # a pendulum is lowest where it is fastest
    return x


def _plucks(G, k):
    """For move k: when the globe passes each leg, how near, and at which light of the leg."""
    got = G["plucks"].get(k)
    if got is None:
        ts = _start(k) + np.linspace(0.8, 5.8, 25)
        path = _where(G, _stop, k, ts)
        d = np.linalg.norm(G["mid"][:, None] - path, axis=2)
        i = np.argmin(d, 1)
        r = np.linalg.norm(G["X"] - path[i[G["leg"]]], axis=1)
        o = np.lexsort((r, G["leg"]))
        first = o[np.r_[True, np.diff(G["leg"][o]) != 0]]
        s0 = np.zeros(len(i))
        s0[G["leg"][first]] = G["s"][first]
        got = (ts[i], _smooth((0.52 - d.min(1)) / 0.25) * G["calm"], s0)
        if len(G["plucks"]) > 16:
            G["plucks"].clear()
        G["plucks"][k] = got
    return got


def _globe(u, soft=0.0):
    """Across the globe: its light, a full body with a soft edge, and its heat, held in the heart."""
    body = 1 - _smooth((u - 0.44 + soft) / (0.88 + soft))
    return (0.84 + 0.16 * np.exp(-(u / 0.5) ** 2)) * body, 1 - _smooth((u - 0.18 + soft) / (0.74 + soft))


def _reach(a):
    """How far the crest has run, a seconds after the sun opened."""
    a = np.maximum(a, 0.0)
    return 0.22 * a + 0.045 * a * a


def render(xyz, t, params, ctx=None):
    X = np.asarray(xyz, np.float64).reshape(-1, 3)
    n = len(X)
    f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), np.float32 if f32 else np.uint8)
    G = _geo(X, ctx)
    leg, s = G["leg"], G["s"]
    p = {k: float(params.get(k, v)) for k, v in DEFAULTS.items()}
    t = float(t) * p["speed"]
    d = 0.04 + 0.70 * p["delay"]
    k = _move(t)
    # The last opening of the sun: k0 numbers the palette it ended.
    k0 = k if t - _start(k) >= STOP else k - 1
    age = t - _start(k0) - STOP
    bloom = _smooth(age / 0.9) * np.exp(-max(age - 0.9, 0) / 1.6)
    sun = _stop(G, k0 + 1)
    r = np.linalg.norm(X - sun, axis=1)
    # The globe at three moments.
    F, hot = np.empty((n, 3)), np.empty((n, 3))     # light and heat of each moment
    R = (0.17 + 0.44 * p["size"]) * (1 + 0.30 * bloom)
    out = np.full(n, 9.0)
    at = t - d * np.arange(3)
    for stop, scale in ((_stop, 1.0), (_side, 0.62)):
        C = _where(G, stop, k, at)
        for i in range(3):
            u = np.sqrt(((X - C[i]) ** 2).sum(1)) / (R * scale)
            v, w = _globe(u, 0.0 if scale == 1 else 0.2)
            F[:, i] = v if scale == 1 else np.maximum(F[:, i], 0.70 * v)
            hot[:, i] = w if scale == 1 else np.maximum(hot[:, i], w)
            out = np.minimum(out, u)
        if scale == 1:
            pool = np.exp(-((X[:, [0, 2]] - C[1, [0, 2]]) ** 2).sum(1) / (1.3 * R) ** 2) * G["floor"]
    room = 1 - _smooth(F.max(1) * 1.3)          # inside the globe the globe alone speaks
    # The crest: a sharp face, a long wake.
    for i in range(3):
        rho = _reach(age - 0.30 * d * i)
        q = rho - r
        w = 0.21 + 0.15 * rho
        crest = np.where(q < 0, np.exp(-(q / w) ** 2), np.exp(-q / (1.1 * w))) * _smooth(age / 1.4) / (1 + 0.5 * rho)
        F[:, i] = np.maximum(F[:, i], crest)
        hot[:, i] = np.maximum(hot[:, i], crest ** 2)      # white-hot by the sun, pure colour far out
    # The long rest that ends an epoch: the light stays on every wire and climbs it, then leaves from the sun outward.
    phase = s * 0.17 + leg * 2.4 - t * 0.8
    swell = (0.5 + 0.5 * np.sin(phase)) ** 5
    if np.mod(k0, MOVES) == MOVES - 1:
        for i in range(3):
            a = age - 0.30 * d * i
            full = _smooth((_reach(a) - r) / 0.4) * (1 - _smooth((_reach(a - 5.0) - r) / 0.5)) * (0.30 + 0.62 * swell)
            F[:, i] = np.maximum(F[:, i], full)
            hot[:, i] = np.maximum(hot[:, i], full)
    # Sparks: thrown up and down each wire that the globe passes, they run, tire and stand.
    for q in (k, k - 1):
        hit, force, s0 = _plucks(G, q)
        for i in range(3):
            a = t - i * d - hit
            g = np.maximum(a, 0.0)
            run = (12 + 18 * p["beads"]) * (1 - np.exp(-g / 1.7))
            glow = force * _smooth(a / 1.3) * (1 - _smooth((a - 4.0) / 3.5))
            if glow.max() <= 0:
                continue
            tail = 2.2 + 8.0 * np.exp(-g / 1.0)
            back = np.abs(s - s0[leg]) - run[leg]          # beyond the head, on either side
            v = np.where(back > 0, np.exp(-(back / 1.5) ** 2), np.exp(back / tail[leg]))
            v *= np.minimum(2.2 * p["beads"] * room * glow[leg], 1.0)
            F[:, i] = np.maximum(F[:, i], v)
            hot[:, i] = np.maximum(hot[:, i], v)
    # Each light changes palette as the crest passes it.
    m = _smooth((_reach(age) - r) / (0.20 + 0.15 * _reach(age)) + 0.5)[:, None, None] if age < 12 else 1.0
    pal = PALETTES[int(np.mod(k0, len(PALETTES)))] * (1 - m) + PALETTES[int(np.mod(k0 + 1, len(PALETTES)))] * m
    pal = np.broadcast_to(pal, (n, 5, 3))
    lit = F * [1.0, 0.93, 0.84]                 # older light is dimmer
    top = lit.max(1)
    share = F ** 2 + 1e-9
    ink = np.einsum("ni,nic->nc", share / share.sum(1)[:, None], pal[:, :3])
    ink /= ink.max(1)[:, None]
    # White needs all three. One moment alone only pales in its own heart.
    white = np.maximum(_smooth((hot.min(1) - 0.05) / 0.82), 0.24 * hot.max(1) ** 3)[:, None]
    cover = _smooth((top - 0.04) / 0.48)[:, None]        # the stronger light wins, so two hues never mix to grey
    body = (ink * (1 - white) + WHITE * white) * (top * G["dim"])[:, None]
    # The ground: two hues that drift through each other, swells that climb the wires, and what the globe spills.
    h = _smooth(0.5 + 0.45 * np.sin(X @ [2.1, 1.3, 1.7] + t * 0.13))[:, None]
    ground = (pal[:, 3] * (1 - h) + pal[:, 4] * h) * (0.48 + 0.92 * swell)[:, None]
    halo = np.maximum(np.exp(-np.maximum(out - 1, 0) / 0.5), pool)     # it wakes the ground's own hue, and tints it only at the rim
    ground *= 1 + 1.1 * halo[:, None]
    ground += pal[:, 1] * (0.12 * halo ** 4)[:, None]
    rgb = ground * (1 - cover) + body * cover
    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.float32)
    return rgb if f32 else np.rint(rgb).astype(np.uint8)
