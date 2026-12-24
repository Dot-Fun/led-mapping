"""Burning Through: a white-hot seam burns one world of colour open onto the next, and the old world fights back."""
import zlib

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

NAME = "Burning Through"
DESCRIPTION = ("A white-hot seam edged in gold burns the world you see open onto another world hidden behind it, while the old "
               "one pushes back. Every world has a glowing heart, and from it runs the spark that will burn that world down.")
DEFAULTS = {"speed": 1.0, "raggedness": 0.5, "rim": 0.5, "fuses": 0.5, "regret": 0.5}

F32 = np.float32
TAU = 2 * np.pi
EVERY = 9.0          # seconds from one burn to the next
LIFE = 3 * EVERY     # seconds for a burn to cross the whole place, so three are always alight
RUN = 4.2            # seconds the spark runs before it opens a hole
START, END = -.05, 1.85

# Each world climbs a ramp: shadow in a neighbour hue, body, light, near white. Then the same for its heart, in a third hue.
WORLDS = np.array([
    [(.050, 0, .26), (.24, 0, .34), (1, .010, .46), (1, .46, .80), (1, .13, .05), (1, .62, .32)],         # magenta, coral heart
    [(0, .020, .26), (0, .17, .25), (0, .78, .62), (.45, 1, .90), (.02, 1, .30), (.62, 1, .62)],          # turquoise, green heart
    [(0, .055, .36), (.07, 0, .52), (.62, .010, 1), (.95, .54, 1), (1, 0, .34), (1, .50, .66)],           # violet, rose heart
    [(.130, 0, .120), (.42, 0, .040), (1, .070, .012), (1, .46, .20), (1, .34, 0), (1, .80, .32)],        # ember, amber heart
    [(.060, 0, .28), (0, .050, .50), (0, .34, 1), (.40, .88, 1), (0, .90, .78), (.60, 1, .95)]], F32)     # azure, aqua heart
LIP, GOLD, WHITE = np.array([(1, .22, 0), (1, .44, .01), (1, .95, .85)], F32)
NR = 1024


def _ramp(cols, at):
    return np.stack([np.interp(np.linspace(0, 1, NR), at, cols[:, c]) for c in range(3)], 1)


BODY = np.stack([_ramp(w[:4], (0, .31, .72, 1)) for w in WORLDS]).astype(F32)
HEART = np.stack([_ramp(w[[0, 4, 5]], (0, .62, 1)) for w in WORLDS]).astype(F32)


def _h(*a):
    """A fixed hash of whole numbers to 0..1."""
    x = 0x9E3779B97F4A7C15
    for v in a:
        x = ((x ^ (int(v) & 0xFFFFFFFFFFFFFFFF)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 29
    x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return ((x ^ (x >> 32)) & 0xFFFFFFFF) / 4294967296.0


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _waves(p, seed, n, lo, hi):
    """Plane waves with wavelengths from lo to hi, as phases."""
    r = np.random.default_rng(seed)
    k = r.normal(size=(n, 3))
    k *= TAU / r.uniform(lo, hi, (n, 1)) / np.linalg.norm(k, axis=1, keepdims=True)
    return (p @ k.T + r.uniform(0, TAU, n)).T


class Geo:
    def __init__(self, xyz, ctx):
        n = self.n = len(xyz)
        p = self.p = xyz.astype(np.float64)
        idx, cid = np.arange(n), np.zeros(n, int)
        if ctx is not None and getattr(ctx, "led_indices", None) is not None and len(ctx.led_indices) == n:
            idx = np.asarray(ctx.led_indices)
            c = getattr(ctx, "controller_ids", None)
            if c is not None and len(c) == n:
                cid = np.unique(np.asarray([str(v) for v in c]), return_inverse=True)[1]
        o = self.o = np.lexsort((idx, cid))
        step = np.linalg.norm(np.diff(p[o], axis=0), axis=1)
        brk = (step > .1) | (np.diff(cid[o]) != 0)
        self.first = np.concatenate([[0], np.flatnonzero(brk) + 1])
        self.s = np.concatenate([[0], np.cumsum(np.where(brk, 0, step))])
        rng = np.random.default_rng(77)
        self.rr = rng.random(n)
        self.wire = .10 + .90 * rng.random(n) ** 2.3              # some wires blaze, some only glow
        self.rank = rng.random(n)                                # the order in which wires become fuses
        self.ember = np.clip((rng.random(n) - .94) / .06, 0, 1).astype(F32)
        self.lit, self.beat = np.flatnonzero(self.ember), rng.random((2, n))
        self.tear = np.sin(_waves(p, 11, 7, .55, .95)).sum(0) / 2.6 + .5 * np.sin(_waves(p, 12, 6, .20, .36)).sum(0) / 2.4
        self.fold = _waves(p, 30, 4, .60, 1.5).astype(F32)
        self.push = _waves(p, 60, 4, .85, 1.7).astype(F32)

        # the wires, joined where they pass close, for sparks to run on
        tree = cKDTree(p)
        pr = tree.query_pairs(.12, output_type="ndarray")
        a, b = np.concatenate([o[:-1][~brk], pr[:, 0]]), np.concatenate([o[1:][~brk], pr[:, 1]])
        far = np.linalg.norm(p[a] - p[b], axis=1)
        cost = np.concatenate([np.full((~brk).sum(), .5), np.full(len(pr), 1.6)]) * far + 1e-5
        while True:
            _, lab = connected_components(coo_matrix((cost, (a, b)), (n, n)), directed=False)
            if lab.max() == 0:
                break
            small = np.argmin(np.bincount(lab))
            ins, out = np.flatnonzero(lab == small), np.flatnonzero(lab != small)
            dd, j = cKDTree(p[out]).query(p[ins])
            k = int(np.argmin(dd))
            a, b, cost = np.append(a, ins[k]), np.append(b, out[j[k]]), np.append(cost, 1.6 * dd[k] + 1e-5)
        i, j = np.minimum(a, b), np.maximum(a, b)
        q = np.lexsort((cost, j, i))
        i, j, cost = i[q], j[q], cost[q]
        keep = np.concatenate([[True], (np.diff(i) != 0) | (np.diff(j) != 0)]) if len(i) else np.zeros(0, bool)
        self.g = coo_matrix((cost[keep], (i[keep], j[keep])), (n, n)).tocsr()

        # hearts: places with many lights around, well apart, in two halves of the site that take turns
        cell = np.unique(np.round(p / .06), axis=0) * .06        # so a dense panel counts for no more than its size
        m = np.array([len(v) for v in cKDTree(cell).query_ball_point(p, .45)])
        good = m >= .45 * m.max()
        good &= p[:, 1] <= np.percentile(p[good, 1], 30)         # low down, so a hole stands on the ground and arches up
        sd = [int(np.argmax(np.where(good, m, -1)))]
        dm = np.linalg.norm(p - p[sd[0]], axis=1)
        while len(sd) < min(12, n):
            sd.append(int(np.argmax(np.where(good, dm, -1))))
            dm = np.minimum(dm, np.linalg.norm(p - p[sd[-1]], axis=1))
        sd = np.array(sd)
        q = p[sd] - p[sd].mean(0)
        sd = sd[np.argsort(q @ np.linalg.svd(q)[2][0], kind="stable")]
        self.half = sd[:(len(sd) + 1) // 2], sd[len(sd) // 2:]
        self.burns = {}

    def heart(self, n):
        h = self.half[n % 2]
        j = int(_h(n // 2, n % 2, 3) * len(h))
        if j == int(_h(n // 2 - 1, n % 2, 3) * len(h)):
            j += 1
        return int(h[j % len(h)])

    def burn(self, n, rag):
        key = (n, round(rag * 50))
        B = self.burns.get(key)
        if B is None:
            while len(self.burns) > 11:
                self.burns.pop(next(iter(list(self.burns))), None)
            B = self.burns[key] = Burn(self, n, rag)
        return B


class Burn:
    """Everything about burn n that does not change with time."""

    def __init__(self, G, n, rag):
        p, self.world = G.p, n % len(WORLDS)
        at = G.heart(n)
        q = (p - p[at]) * (.8, 1, .8)                            # a hole is a little wider than it is high
        d = np.linalg.norm(q, axis=1)
        # where the seam faces up or down every bystander sees it edge on, as a line: there it burns white
        self.crown = _smooth((np.abs(q[:, 1]) / np.maximum(d, .02) - .20) / .55).astype(F32)
        ray = (p - p[at]) / np.maximum(d, 1e-6)[:, None] * (.35 + .30 * np.sqrt(d))[:, None]
        finger = np.sin(_waves(ray, 200 + n % 997, 6, .45, .90)).sum(0) / 2.4
        torn = np.maximum(d + .38 * rag * rag * (.6 * G.tear + finger) * _smooth(d / .5), 0)
        # far off, where lights are sparse, the fire runs and widens
        self.d = (torn / (1 + max(1 / 1.3 - 1 / max(torn.max(), 1e-6), 0) * torn)).astype(F32)
        self.core = np.exp(-(d / .23) ** 2).astype(F32)

        # lights stream outward along every strand, from the point of it that is nearest the heart.
        # a strand is a stretch of wire between two places where the wire turns back toward the heart
        do = d[G.o]
        w = np.hanning(23) / np.hanning(23).sum()
        sm = np.convolve(np.pad(do, 11, mode="edge"), w, "valid")
        far = np.flatnonzero((sm[1:-1] >= sm[:-2]) & (sm[1:-1] > sm[2:])) + 1
        first = np.union1d(G.first, far)
        run = np.searchsorted(first, np.arange(G.n), "right") - 1
        low = np.minimum.reduceat(do, first)
        near = np.zeros(len(first), int)
        hit = np.flatnonzero(do <= low[run])
        near[run[hit]] = hit
        self.c, self.r, self.w, self.rank = np.empty((4, G.n), F32)
        self.c[G.o], self.r[G.o] = np.abs(G.s - G.s[near][run]), G.rr[run]
        self.w[G.o], self.rank[G.o] = G.wire[run], G.rank[run]

        # the way the spark runs here from the heart of the world before
        z, path = at, []
        _, pred = dijkstra(G.g, directed=False, indices=G.heart(n - 1), return_predecessors=True)
        while z >= 0 and len(path) < G.n:
            path.append(z)
            z = int(pred[z])
        q = p[path[::-1]]
        if len(q) > 6:                                           # soften the corners
            w = np.hanning(9)[1:-1] / np.hanning(9).sum()
            q = np.stack([np.convolve(np.pad(v, 3, mode="edge"), w, "valid") for v in q.T], 1)
        self.way, self.L = q, np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        off, j = cKDTree(q).query(p, distance_upper_bound=.12)
        self.ti = np.flatnonzero(np.isfinite(off))
        self.tl, self.ts = self.L[j[self.ti]], np.exp(-(off[self.ti] / .07) ** 2)

    def spark(self, G, q):
        """The heart of the old world lets go of a white spark, which runs the wires with a long tail. q is the time to go."""
        q = RUN - q
        if q < -1.6 or q > RUN + 1.8:
            return None
        x = np.clip(q / RUN, 0, 1)
        l = (x * x * (3 - 2 * x) * .4 + .6 * x) * self.L[-1]
        head = np.array([np.interp(l, self.L, v) for v in self.way.T])
        wide = max(1, self.L[-1] / 1.2)                          # a long run is a fast one, so its head is softer
        g = np.exp(-((G.p - head) ** 2).sum(1) / (.085 * wide) ** 2)
        back = l - self.tl
        tail = .8 * np.exp(-np.maximum(back, 0) / .5) * _smooth(back / (.2 * wide)) * self.ts
        g[self.ti] = np.maximum(g[self.ti], tail)
        return (g * _smooth((q + 1.6) / 1.6) * _smooth((RUN + 1.8 - q) / 1.8)).astype(F32)


def _stream(X, t, lam, v, tail):
    """Lights with long tails that run outward along every wire. 0..1."""
    x = X.c * F32(1 / lam) + X.r + F32((-v * t / lam) % 1.0)
    x = 1 - (x - np.floor(x))
    return 1.6 * np.exp(x * F32(-lam / tail)) * _smooth(x * F32(lam / .15)) * (1 - x)


def _world(X, t, u, shade, glint, s, wide=1.0):
    """The light of a world: hot behind the seam, then shadow, streams along the wires, and a heart. u is depth behind the seam."""
    calm = 1 - _smooth((s - EVERY + 3) / 8)                       # it settles as the next hole opens in it
    heat = np.exp(-np.maximum(u, 0) / F32(.05 + .07 * wide))
    x = (.03 + .26 * shade) * F32(.72 + .28 * calm) + .56 * heat
    x = x + X.w * _stream(X, t, 1.25, .25, .20) * (.35 + .4 * shade) * F32(.45 + .55 * calm)
    core = X.core * F32((.92 + .10 * np.sin(TAU * s / 7.0)) * _smooth(s / 3.0))
    body = BODY[X.world][(np.clip(x, 0, 1) * (NR - 1)).astype(np.int32)]
    heart = HEART[X.world][(np.clip(core + .25 * x, 0, 1) * (NR - 1)).astype(np.int32)]
    out = body + (heart - body) * _smooth(X.core * 1.6)[:, None]
    spot = (glint * np.exp(-np.maximum(u, 0) / F32(.35)))[:, None]
    return out * (1 - _smooth(spot / .4)) + GOLD * spot


_G = {}


def _geo(xyz, ctx):
    wiring = [getattr(ctx, a, None) for a in ("led_indices", "controller_ids")]
    key = (xyz.shape, zlib.crc32(xyz.tobytes()), *[0 if a is None else zlib.crc32(np.asarray(a).tobytes()) for a in wiring])
    g = _G.get(key)
    if g is None:
        if len(_G) > 3:
            _G.clear()
        g = _G[key] = Geo(xyz, ctx)
    return g


def render(xyz, t, params, ctx=None):
    xyz = np.ascontiguousarray(np.asarray(xyz, F32).reshape(-1, 3))
    get = lambda k: float(np.clip(params.get(k, DEFAULTS[k]), 0, 1))
    if len(xyz) < 2:
        rgb = np.full((len(xyz), 3), (0, 60, 64), F32)
        return rgb if params.get("_float32") else rgb.astype(np.uint8)
    G = _geo(xyz, ctx)
    t = float(t) * float(params.get("speed", 1.0))
    rag, wide, fus, regret = get("raggedness"), .50 * 5.4 ** get("rim"), get("fuses"), get("regret")
    n = int(np.floor(t / EVERY))
    age = t - n * EVERY
    if age > 3:
        G.burn(n + 2, rag)                                       # made ready early, so no frame waits for it

    wave = lambda P, rates: np.sin(P + ((np.array(rates) * t) % TAU).astype(F32)[:, None])
    shade = np.clip(.5 + .26 * wave(G.fold, (.23, -.17, .12, -.29)).sum(0), 0, 1)
    turn = (.42, -.31, .36, -.48)
    push = wave(G.push, turn).sum(0) / 2.2                       # where the old world pushes back, -1..1
    gain = np.cos(G.push + ((np.array(turn) * t) % TAU).astype(F32)[:, None])
    gain = gain[::2].sum(0) / 2.2 - gain[1::2].sum(0) / 2.2      # and where it is gaining ground now
    glint = np.zeros(len(xyz), F32)                              # a few single lights are embers
    e = G.lit
    glint[e] = np.maximum(np.sin(TAU * ((.22 + .2 * G.beat[0, e]) * t % 1.0 + G.beat[1, e])), 0) ** 3 * G.ember[e]

    out = _world(G.burn(n - 3, rag), t, 9.0, shade, glint, t - (n - 3) * EVERY)     # the last world to win lies under the rest
    for m in range(n - 2, n + 1):
        X = G.burn(m, rag)
        s = t - m * EVERY
        a, h = s / LIFE, _h(m, 8)
        R = START + (END - START) * (.78 * a + .22 * a * a + .010 * (np.sin(TAU * (3 * a + h)) - np.sin(TAU * h)))
        grip = regret * .24 * _smooth((R + .02) / .35)
        u = F32(R) - X.d - F32(grip) * push
        lit = _smooth(s / 1.0)
        # the skin: old light presses on the seam where it gains, and fuses run ahead of the fire into it
        ahead = np.exp(np.minimum(u, 0) / .13) * _smooth(1 - u / .06)
        out = out * (1 + F32(2.2 * regret * lit) * ahead * np.maximum(gain, 0))[:, None]
        if fus > 0:
            f = _stream(X, t, .95, .22, .12 + .20 * fus) * np.exp(np.minimum(u + .05, 0) / (.12 + .50 * fus ** 1.5))
            f = f * _smooth((1.08 * fus ** 1.5 - X.rank) / .06) * F32(lit)
            f = np.minimum(f, 1)[:, None]
            out = out * (1 - _smooth(f / .4)) + f * (GOLD + (WHITE - GOLD) * _smooth((f - .5) / .4))
        # the hole
        hole = _smooth(u / (.05 * wide) + .5)[:, None]
        out = out * (1 - hole) + _world(X, t, u, shade, glint, s, wide) * hole
        # the seam: orange, gold, white
        thin = wide * (.70 + .30 * X.crown)
        lip = np.exp(-((u + .030 * thin) / (.040 * thin)) ** 2)[:, None]
        hot = np.exp(-((u - .012 * wide) / ((.032 + .018 * X.crown) * wide)) ** 2)[:, None] * X.crown[:, None]
        fire = LIP + (GOLD - LIP) * lip
        lip, hot = lip * F32(lit), hot * F32(lit)
        out = out * (1 - lip) + fire * lip * (.35 + .65 * X.crown[:, None])
        out = out * (1 - hot) + WHITE * hot
    g = G.burn(n + 1, rag).spark(G, EVERY - age)
    if g is None:
        g = G.burn(n, rag).spark(G, -age)
    if g is not None:
        out = out + (WHITE - out) * g[:, None]
    out = np.clip(out, 0, 1) * 255
    if params.get("_float32"):
        return out.astype(F32, copy=False)
    return (out + .5).astype(np.uint8)
