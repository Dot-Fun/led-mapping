"""The Slipped Solid: a giant thing of light that is cut in two, and whose halves fall through each other.

Object n topples over twice, cracks and slips. Then its halves sink into one another. What has crossed the cut is
already the next object, in the other temperature: ice comes out as fire. For a moment it stands inside out.
Then the halves fall back through each other and lock, and by then the whole place has changed temperature too.
Everything is a pure function of t. Only the geometry and the dice are cached."""
import zlib

import numpy as np
from scipy.signal import find_peaks

NAME = "The Slipped Solid"
DESCRIPTION = ("One giant object of light topples over in the trees and cracks in two, and its halves sink through each other: ice goes in, "
               "fire comes out, and it is a different object. Each time, the whole place trades fire for ice.")
DEFAULTS = {"speed": 1.0, "slip": 0.5, "rim": 0.6, "suspense": 0.4, "ember": 0.5}


def _f(a):
    return np.array(a, np.float32)


# colours of the body: three ices, three fires, and the rare gold. Lit side, deep side, skin
LIT = _f([[.01, .26, 1.], [.0, .85, .78], [.0, .90, .30], [1., .30, .0], [1., .11, .0], [1., .01, .15], [1., .40, .0]])
DEEP = _f([[.10, .0, .50], [.0, .06, .42], [.0, .10, .50], [.55, .0, .05], [.55, .0, .05], [.48, .0, .10], [.55, .03, .0]])
SKIN = _f([[.14, .56, 1.], [.10, 1., .88], [.12, 1., .48], [1., .66, .16], [1., .42, .20], [1., .30, .42], [1., .72, .20]])
WHITE = _f([[.80, 1., .97], [1., .93, .74]])                          # white ice, white fire
BURN = _f([[1., .46, .03]])                                             # two halves in one place


def _ramp(*stops):
    return np.stack([np.interp(np.linspace(0, 1, 256), (0, .3, .62, 1), c) for c in zip(*stops)], 1).astype(np.float32)


# the ground is always of the other temperature: two fires round ice, two ices round fire. The two drift through each other
GROUND = np.stack([_ramp((.17, .0, .03), (.34, .01, .008), (.85, .11, .0), (1, .52, .04)),    # ruby, vermilion, gold
                   _ramp((.11, .0, .08), (.27, .0, .055), (.82, .02, .07), (1, .27, .05)),     # wine, crimson, coral
                   _ramp((.05, .0, .26), (.0, .05, .50), (.0, .34, .92), (.40, 1, .95)),      # indigo, azure, aqua
                   _ramp((.05, .0, .25), (.035, .0, .55), (.02, .14, 1.), (.20, .72, 1.))])   # violet blue, azure

T = 22.0                        # one object, from lock to lock
OPEN = 6.0                      # the score of a cycle starts this long after a lock
CRACK, SINK, BACK, LOCK = 3.4, 5.4, 13.2, T - OPEN
TOPPLE = ((.6, 4.), (4.9, 4.))  # after a lock the object falls over twice: start, length
DEPTH = .28                     # how far each half sinks past the cut
TURN = .24                      # it never stops turning, radians a second
BREATH = 6.2
RARE = 12                       # one object in twelve is Saturn
C0 = np.array([.13, .03, -.44])
CP = np.array([-.16, -.045, .965])
PANEL_SCALE = .40               # a small copy lives on the panel
FORMS = ("globe", "pyramid", "dome", "mushroom", "heart", "diamond", "cube", "saturn")


# ---------------------------------------------------------------- the solids
def _frustum(r, y, y0, y1, r0, r1):
    k = (r1 - r0) / (y1 - y0)
    return np.maximum((r - r0 - k * (y - y0)) / np.hypot(1., k), np.maximum(y0 - y, y - y1))


def _form(i, x, y, z):
    """Signed distance to solid i, centred on the origin."""
    if i == 0:
        return np.sqrt(x * x + y * y + z * z) - .56
    if i == 1:
        return _frustum(np.maximum(np.abs(x), np.abs(z)), y, -.38, .42, .66, .0)
    if i == 4:                                   # heart
        k = .80
        a, b = np.abs(x) / k, (y + .42) / k
        m = .5 * np.maximum(a + b, 0)
        g = np.sqrt(np.minimum(a * a + (b - 1) ** 2, (a - m) ** 2 + (b - m) ** 2)) * np.sign(a - b)
        g = np.where(a + b > 1, np.sqrt((a - .25) ** 2 + (b - .75) ** 2) - .35355, g) * k
        return np.maximum(g, np.abs(z) - .33)
    if i == 6:
        return np.maximum(np.maximum(np.abs(x), np.abs(y)), np.abs(z)) - .43
    r = np.sqrt(x * x + z * z)
    if i == 7:                                   # Saturn, its ring aslant
        a, b = .92 * y - .39 * x, .92 * x + .39 * y
        w = np.sqrt(b * b + z * z)
        return np.minimum(np.sqrt(w * w + a * a) - .38, np.maximum(np.abs(w - .70) - .16, np.abs(a) - .07))
    if i == 5:                                   # cut diamond, point down
        return np.maximum(np.maximum((r - 1.17 * (y + .38)) * .65, (r - .62 + 1.2 * (y - .15)) * .64), y - .34)
    if i == 2:
        return np.maximum(np.sqrt(r * r + ((y + .30) * 1.1) ** 2) - .62, -.33 - y)
    return np.minimum(np.maximum(np.sqrt(r * r + ((y + .06) * 1.45) ** 2) - .64, -.06 - y), _frustum(r, y, -.40, .0, .24, .18))


# ---------------------------------------------------------------- the wires
_GEO = {}


def _smooth(a, w=7):
    h = min(w, len(a) if len(a) % 2 else len(a) - 1) // 2
    return np.convolve(np.pad(a, h, mode="reflect", reflect_type="odd"), np.ones(2 * h + 1) / (2 * h + 1), "valid") if h else a.copy()


def _geometry(xyz, ctx):
    n = len(xyz)
    cid = getattr(ctx, "controller_ids", None) if ctx is not None else None
    idx = getattr(ctx, "led_indices", None) if ctx is not None else None
    idx = np.arange(n) if idx is None or len(idx) != n else np.asarray(idx)
    key = (n, zlib.crc32(np.ascontiguousarray(xyz).tobytes()), zlib.crc32(np.ascontiguousarray(idx).tobytes()),
           hash(tuple(cid)) if cid is not None else 0)
    g = _GEO.get(key)
    if g is not None:
        return g
    cid = np.zeros(n, int) if cid is None or len(cid) != n else np.unique(np.asarray(cid).astype(str), return_inverse=True)[1]
    o = np.lexsort((idx, cid))
    X = np.nan_to_num(np.asarray(xyz, float))[o]
    step = np.r_[0., np.linalg.norm(np.diff(X, axis=0), axis=1)]
    cut = (step[1:] > .1) | (np.diff(cid[o]) != 0)
    leg, s, mid, L, k = np.zeros(n, int), np.zeros(n), [], [], 0
    for r in np.split(np.arange(n), np.where(cut)[0] + 1):
        y = _smooth(X[r, 1])
        turn = np.sort(np.r_[find_peaks(y, prominence=.1)[0], find_peaks(-y, prominence=.1)[0]]).astype(int)
        s[r] = np.cumsum(np.r_[0., step[r[1:]]])
        for q in np.split(r, turn):
            if len(q):
                leg[q], k = k, k + 1
                mid.append(X[q].mean(0))
                L.append(step[q[1:]].sum())
    # the dense panel by the tent is made of many short pieces of wire
    panel = (np.linalg.norm((np.array(mid) - CP) * [1, 1.5, 1], axis=1) < .36) & (np.array(L) < .45)
    ax = np.array([1., 0.])
    if panel.any():
        pm = X[panel[leg]][:, [0, 2]]
        ax = np.linalg.svd(pm - pm.mean(0), full_matrices=False)[2][0]
    pan = panel[leg]
    u = (X - CP)[:, [0, 2]] @ ax
    loc = np.where(pan[:, None], np.c_[u, X[:, 1] - CP[1], 0 * u] / PANEL_SCALE, X - C0)
    far = np.linalg.norm((X - C0)[:, [0, 2]], axis=1)
    g = {"o": o, "leg": leg, "s": s, "loc": loc.astype(np.float32), "pan": pan, "far": far.astype(np.float32),
             "spark": s + np.arange(k)[leg] * 1.0507, "xyz": X.T.astype(np.float32)}
    if len(_GEO) > 6:
        _GEO.clear()
    _GEO[key] = g
    return g


# ---------------------------------------------------------------- the score
def _ss(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def _rare(n):
    b, j = divmod(int(n), RARE)
    return j == int(np.random.default_rng([31, b % (1 << 31)]).integers(1, RARE // 2)) * 2 + 1      # always odd: a fire


def _deal(seed, n, m, apart):
    """Card n from packs of m, shuffled so that nothing comes back within `apart` cards."""
    def pack(b):
        return np.random.default_rng([seed, b % (1 << 31)]).permutation(m)
    b, j = divmod(int(n), m)
    p, last = pack(b), set(pack(b - 1)[-apart:]) if apart else set()
    for i in range(apart):
        if p[i] in last:
            k = next(a for a in range(apart, m) if p[a] not in last)
            p[[i, k]] = p[[k, i]]
    return int(p[j])


_PLAN = {}


def _object(n):
    """Form, colours of its two halves, axis it topples about."""
    o = _PLAN.get(n)
    if o is None:
        rng = np.random.default_rng([4243, n % (1 << 31)])
        rare, warm = _rare(n), n % 2
        form = len(FORMS) - 1 if rare else _deal(771, n, len(FORMS) - 1, 3)
        # only a heart is rose
        c = 6 if rare else 5 if warm and FORMS[form] == "heart" else 3 * warm + _deal(909 + warm, n // 2, 3 - warm, 1)
        c2 = 4 if rare else 3 * warm + (2 * rng.integers(2) if c % 3 == 1 else 1)      # always a neighbour, so the pair is one family
        spin, tilt, az, th = rng.uniform(0, 2 * np.pi), rng.uniform(.75, 1.05), rng.uniform(0, 2 * np.pi), rng.choice([-1, 1]) * .4
        ca, sa, ct, st = np.cos(az), np.sin(az), np.cos(tilt), np.sin(tilt)
        o = {"form": form, "warm": warm, "c": c, "c2": int(c2), "axis": np.array([np.cos(spin), 0, np.sin(spin)]),
                 "N": np.array([st * ca, ct, st * sa]), "E": np.cos(th) * np.array([ct * ca, -st, ct * sa]) + np.sin(th) * np.array([-sa, 0., ca])}
        if len(_PLAN) > 60:
            _PLAN.clear()
        _PLAN[n] = o
    return o


def _halves(w, par):
    """How deep the halves have sunk into each other, how far they have slipped, how open the cut is."""
    hang = 3.2 * par["suspense"]                 # they hang inside one another before they let go
    u = w - SINK
    s = -.05 * _ss(0, .8, u) + (DEPTH + .05) * (.47 * _ss(.8, 2.2, u) + .06 * np.clip((u - 1.5) / (hang + 1.4), 0, 1) + .47 * _ss(1.5 + hang, 3. + hang, u))
    s += .011 * float(_ss(1.6, 2.4, u) * _ss(1.9 + hang, 1.3 + hang, u)) * np.sin(8.5 * w)          # and tremble with the strain
    q = np.clip((w - BACK) / (LOCK - BACK), 0, 1)
    s = s - DEPTH * (.2 * q + .8 * q ** 1.9)
    v = max(w - LOCK, 0)
    if v:
        s = -.022 * np.exp(-2.6 * v) * abs(np.sin(5.2 * v))                                          # struck, they spring apart
    x = max(w - CRACK, 0)
    amp = .08 + .40 * par["slip"]
    sh = amp * (1 - np.exp(-1.5 * x) * (np.cos(1.9 * x) + .79 * np.sin(1.9 * x)))
    sh = sh * (1 - .75 * _ss(SINK + .8, SINK + 3., w)) * _ss(LOCK, BACK, w)
    return float(s), float(sh), float(_ss(0, .7, w - CRACK) * _ss(1.1, 0., w - LOCK))


def _topple(o, u, par):
    """Object frame u seconds after its lock. It heaves itself up slowly, hesitates and falls fast."""
    a = 0.
    for at, long in TOPPLE:
        x = np.clip((u - at) / long, 0, 1)
        v = max(u - at - long, 0)
        a += np.pi / 2 * (.25 * x * x * (1.5 - .5 * x) + .75 * x ** (1.6 + 1.5 * par["suspense"])) + .10 * np.exp(-3. * v) * np.sin(6. * v)
    k = o["axis"]
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    ring = .09 * np.exp(-1. * max(u, 0)) * np.sin(3.6 * max(u, 0))           # it rings along the last blow
    return ((1 + .5 * ring) * np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K).astype(np.float32)


# ---------------------------------------------------------------- the light
def _mix(a, b, w):
    return a + (b - a) * w[:, None]


def _figure(g, t, w, A, B, par):
    """Light and cover of the solid, and the distance to it."""
    N, E = _f(A["N"]), _f(A["E"])
    side = np.array([1., -1.], np.float32)
    through, back = w > SINK, w >= BACK
    rest = 1.4 * np.clip((w - BACK + 5.) / 5., 0, 1) ** 1.5                  # the last of the old object is swept out to its tips

    def pose(e):
        c, s = np.cos(TURN * (t + e)), np.sin(TURN * (t + e))
        P = g["loc"] @ _f([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
        m = P @ N
        s, sh, o = _halves(w + e, par)
        size = np.float32(1 + .04 * np.sin(2 * np.pi * (t + e) / BREATH))
        Ma, Mb = _topple(A, w + e + OPEN, par) / size, _topple(B, w + e - LOCK, par) / size
        f, crossed = [], []
        for h in side:
            q = P - _f(h * (sh * E - s * N))
            c = _ss(1., -1., (h * m - rest) / (.05 + .8 * min(rest, .4))) * _ss(0, .9, w - SINK) if through and not back else 1. * back
            fa = 0. if back else _form(A["form"], *(q @ Ma).T)
            f.append(fa + (_form(B["form"], *(q @ Mb).T) - fa) * c if through else fa)
            crossed.append(c * np.ones_like(m))
        if e == 0:                               # what the whole object would fill if it were closed
            k = np.float32(_ss(SINK, SINK + 3.5, w))
            fa = _form(A["form"], *(P @ Ma).T) if k < 1 else 0.
            f.append(fa + (_form(B["form"], *(P @ Mb).T) - fa) * k if k else fa)
        return P, m, np.array(f), side[:, None] * m + s, o, np.array(crossed)

    P, m, f, inner, o, crossed = pose(0.)
    whole, f = f[2], f[:2]
    # fast edges are soft. Looking both ways in time keeps the softening itself slow
    near = [pose(e)[2:4] for e in (-.25, .25)]
    skin_v, face_v = (3.2 * np.hypot(near[0][i] - v, near[1][i] - v) for i, v in enumerate((f, inner)))
    soft, fsoft = np.sqrt(.02 ** 2 + (.42 * skin_v) ** 2 + (.5 * crossed * (1 - crossed) * through) ** 2), np.sqrt(.016 ** 2 + (.42 * face_v) ** 2)
    skin = _ss(1., -1., f / soft)
    half = skin * _ss(-1., 1., inner / fsoft)
    shut = skin.max(0)
    cover = shut + (1 - (1 - half[0]) * (1 - half[1]) - shut) * o
    both = half[0] * half[1] * o

    a = .13 * t                                                              # the lamp walks round it
    lamp = P[:, 0] * .8 * float(np.cos(a)) + P[:, 1] * .55 + P[:, 2] * .8 * float(np.sin(a))
    lit = _ss(-.45, .40, lamp)
    R = np.sqrt((P * P).sum(1))
    swell = .5 + .5 * np.cos(2 * np.pi * (R / 1.1 - (t / BREATH) % 1.)).astype(np.float32)
    ub = w - LOCK
    ig = max(float(_ss(-.1, .9, u) * np.exp(-max(u - .9, 0) / 1.3)) for u in (ub, w + OPEN))
    run = ((g["spark"] - (.35 * t) % 1.7) % 1.7).astype(np.float32)          # sparks run the wires inside it
    spark = np.exp(-run / .12) * _ss(0, .16, run) * _ss(0., -.08, f.min(0))
    # once home, the upper colour pours down through the cut into the lower half
    flood = _ss(-.12, .12, .42 * (ub - .2) - .12 + m) if ub > 0 else 0. * m
    layer = []
    for i in range(2):
        old = np.full(len(m), A["c"])
        new = B["c"] if i == 0 else B["c2"]
        def tint(C):
            c = _mix(C[old], C[new][None], crossed[i])  # noqa: B023
            return _mix(c, C[B["c"]][None], flood) if i and back else c  # noqa: B023
        lt, dp, sk = tint(LIT), tint(DEEP), tint(SKIN)
        wh = _mix(WHITE[[A["warm"]]], WHITE[[B["warm"]]], crossed[i])
        depth = np.clip(-np.maximum(f[i], -inner[i] - 1. + o) / .30, 0, 1)
        lum = (.40 + .60 * lit) * (1 - .70 * par["rim"] * depth) * (.7 + .3 * swell) + .25 * ig
        c = _mix(dp, lt, np.clip(lum, 0, 1))
        c = _mix(c, sk + .3 * (wh - sk), np.clip(1.1 * spark, 0, 1))
        width = .006 + .058 * par["rim"] ** 1.6
        on_skin = np.exp(-((f[i] + width * .7) / (width + .6 * (soft[i] - .02))) ** 2) * _ss(-1., 1., inner[i] / fsoft[i] + 9 * (1 - o)) * (1 - o * half[1 - i])
        on_face = np.exp(-((inner[i] - width * .7) / (width + .6 * (fsoft[i] - .016))) ** 2) * skin[i] * o
        edge = np.clip(np.maximum(on_skin * (.35 + .65 * lit), on_face) * min(1.7 * par["rim"], 1.15) + .3 * ig * on_skin, 0, 1)
        c = _mix(c, sk, np.clip(1.6 * edge, 0, 1))
        layer.append(_mix(c, wh, np.clip(1.9 * edge - .95, 0, 1)))
    share = (half[0] / np.maximum(half.sum(0), 1e-4)).astype(np.float32)
    col = _mix(layer[1], layer[0], share)
    # where the two halves are in the same place they burn, whatever their own colour
    blaze = _mix(BURN, WHITE[[1]], _ss(.02, .17, np.minimum(-f, inner).min(0)) * .85)
    col = _mix(col, blaze, both * (1 - .5 * np.clip(on_face, 0, 1)))
    # a hairline runs out along the cut before it slips
    seam = _ss(-1.3, -.4, w - CRACK - .5 * R) * _ss(.8, 0., w - CRACK) * np.exp(-(m / .026) ** 2)
    col = _mix(col, WHITE[[A["warm"]]], np.clip(seam, 0, 1))
    # the room the two halves have left keeps a deep glow, so the whole object is never lost
    room = _ss(1., -1., whole / .05) * o
    turned = np.full(len(m), _ss(SINK, SINK + 3.5, w))
    glow = _mix(*(.65 * DEEP[[C["c"]]] + .35 * LIT[[C["c"]]] for C in (A, B)), turned)
    col = _mix(glow, col, np.where(room > cover, cover / np.maximum(room, 1e-3), 1))
    return col, np.maximum(cover, room).astype(np.float32), np.minimum(whole, f.min(0)), lamp, R


def render(xyz, t, params, ctx=None):
    xyz = np.asarray(xyz)
    n = len(xyz)
    params = params or {}
    f32 = bool(params.get("_float32"))
    if n == 0:
        return np.zeros((0, 3), np.float32 if f32 else np.uint8)
    par = {k: float(np.clip(params.get(k, v), 0, 1)) if k != "speed" else 0. for k, v in DEFAULTS.items()}
    t = float(t) * float(params.get("speed", 1.)) + 11.
    g = _geometry(xyz, ctx)
    cyc, w = divmod(t, T)
    A, B = _object(int(cyc)), _object(int(cyc) + 1)
    col, cover, f, lamp, R = _figure(g, t, w, A, B, par)

    s, far, (x, y, z) = g["s"], g["far"], g["xyz"]
    phase = g["leg"] * 2.399963
    # the living ground: coals creep along the wires, wide beds drift, and the solid shines on what is near its lit side
    c1 = ((s / 1.15 - .075 * t + phase) % 1.).astype(np.float32)
    c2 = .5 + .5 * np.sin((2 * np.pi * (s / 1.7 + .031 * t) + phase * 3) % (2 * np.pi)).astype(np.float32)
    bed = .5 + .5 * np.sin(2.1 * x + 1.3 * z + 1.5 * y + (.23 * t) % (2 * np.pi)) * np.sin(1.7 * z - 1.1 * x - (.17 * t) % (2 * np.pi))
    shine = np.exp(-((f - .30) / .16) ** 2) * _ss(-.3, .8, lamp / np.maximum(R, .1) + .1)
    fan = (.5 + .5 * np.cos(2 * np.pi * (far / 1.1 - (t / BREATH) % 1.))) ** 3
    under = .5 + .5 * _ss(.0, .24, f)                                         # the solid stands in its own shadow
    coal = np.where(c1 < .94, (c1 / .94) ** 6, (1 - c1) / .06) * (.3 + .7 * c2)
    heat = (.03 + .30 * bed * bed + .10 * c2 * bed + .12 * fan * bed + .26 * shine) * under * (.30 + 1. * par["ember"]) + coal * (.15 + .75 * par["ember"])
    # each blow sends a wave of heat out through the ground, the lock the strongest
    falls = [at + long for at, long in TOPPLE]
    for at, power in [(LOCK, .5), (falls[1] - OPEN, .28), (falls[0] - OPEN, .28), (LOCK + falls[0], .28), (LOCK - T, .5)]:
        u = w - at
        if 0 < u < 6:
            heat = heat + (1 - heat) * power * np.exp(-((far - .3 - .62 * u) / .22) ** 2) * float(_ss(0, .6, u) * _ss(6., 2., u))
    # as the halves sink through each other the other temperature spreads out from them
    turned = _ss(-.22, .22, .62 * (w - SINK - 1.) - far + .2) if w > SINK else 0. * far
    j = np.clip(heat * 255, 0, 255).astype(np.intp)
    drift = _ss(-.8, .8, .8 * np.sin(1.1 * x - .9 * z + .8 * y + (.09 * t) % (2 * np.pi)) + .9 * (far - .9))
    ground = [_mix(GROUND[2 * k][j], GROUND[2 * k + 1][j], drift) for k in (A["warm"], B["warm"])]
    out = _mix(*ground, turned)
    out = _mix(out, col, cover * np.where(g["pan"], .5, 1.).astype(np.float32))
    res = np.empty((n, 3), np.float32)
    res[g["o"]] = np.clip(np.nan_to_num(out), 0, 1) * 255
    return res if f32 else np.rint(res).astype(np.uint8)
