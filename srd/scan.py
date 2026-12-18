"""Reading SR-D blocks from the frames of a film scan (one whole film frame per image, perforations visible).

`Reader.frame(index, strip)` takes the part of a frame that holds the SR-D track (grayscale) and returns the
blocks it could read, as 19 x 38 byte grids with a confidence map. The perforations give the place of each block
to within a few pixels; the exact corners are then fitted on the fixed patterns of a block (corner marks, logo,
text). From one frame to the next the correction to apply to that first guess hardly changes, so it is tried
first, which avoids most of the search. Blocks cut between the bottom of a frame and the top of the next are
kept as two halves and joined by `Reader.stitched()`.
"""
import os
import numpy as np, cv2

_T = None
U = (np.arange(76) + .5) / 76; _uu, _vv = np.meshgrid(U, U); PU = np.stack([_uu, _vv, np.ones_like(_uu)], -1)
SRC = np.float32([[0, 0], [1, 0], [0, 1], [1, 1]])
DIH = [lambda b: b, lambda b: b[:, ::-1], lambda b: b[::-1], lambda b: b[::-1, ::-1],
       lambda b: b.T, lambda b: b.T[:, ::-1], lambda b: b.T[::-1], lambda b: b.T[::-1, ::-1]]
TXT = np.frombuffer(b'DOLBY SR*D', np.uint8); COLS = [29, 28, 31, 30, 33, 32, 35, 34, 37, 36]
READS = ((0, 1, 15), (2, 2, 25), (3, 2, 25), (5, 3, 25), (8, 3, 35))        # (sharpening, its radius, threshold window)


def template():
    """fixed dots of a block: (mask of the dots that are always the same, their value)"""
    global _T
    if _T is None:
        z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'template.npz'))
        _T = (z['mask'].astype(bool), z['value'].astype(np.uint8))
    return _T


def pts(C):
    """image coordinates of the 76 x 76 dots of the block with corners C.
    The dots sit on a regular grid of the unit square, so each row of the projection is a sum of a term that
    depends on the column only and a term that depends on the line only: 76 + 76 products instead of 5776 x 3."""
    H = cv2.getPerspectiveTransform(SRC, np.float32(C))
    n = (H[:, 0:1] * U)[:, None, :] + (H[:, 1:2] * U + H[:, 2:3])[:, :, None]
    return (n[0] / n[2]).astype(np.float32), (n[1] / n[2]).astype(np.float32)


_ONES = {}; _ALL = np.ones((76, 76), bool); _ALL.setflags(write=False)
_SCORE = {}


def _inside(C, shape):
    """True if the whole block lies well inside the image (then every dot is valid, without testing them)"""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = C.tolist()
    return min(x0, x1, x2, x3) > 1 and max(x0, x1, x2, x3) < shape[1] - 2 and min(y0, y1, y2, y3) > 2.5 and max(y0, y1, y2, y3) < shape[0] - 3.5


def dots(s, C, sh=0, sig=2, win=25, cache=None):
    """dot values of the block with corners C, minus the local threshold; and which dots lie inside the image.
    cache: dict kept for one frame, so that the sharpened strip is computed once per setting, not once per block"""
    if sh == 0: ss = s
    elif cache is None: ss = s + sh * (s - cv2.GaussianBlur(s, (0, 0), sig))
    else:
        if (sh, sig) not in cache:                     # the sharpened strip itself is kept, not rebuilt at every reading
            if sig not in cache: cache[sig] = s - cv2.GaussianBlur(s, (0, 0), sig)
            cache[(sh, sig)] = s + sh * cache[sig]
        ss = cache[(sh, sig)]
    x, y = pts(C); v = cv2.remap(ss, x, y, cv2.INTER_LINEAR)
    if _inside(C, s.shape):                            # the usual case: no dot to leave out, one local mean instead of two
        if win not in _ONES: _ONES[win] = np.maximum(cv2.blur(np.ones((76, 76), np.float32), (win, win)), 1e-3)
        return v - cv2.blur(v, (win, win)) / _ONES[win], _ALL
    valid = (y > 1.5) & (y < s.shape[0] - 2.5) & (x > 0) & (x < s.shape[1] - 1)
    w = valid.astype(np.float32); mu = cv2.blur(np.where(valid, v, 0).astype(np.float32), (win, win)) / np.maximum(cv2.blur(w, (win, win)), 1e-3)
    return v - mu, valid


def score(d, valid, k):
    M, V = template()
    if valid is _ALL:                                  # every dot valid: only the fixed dots are looked at, in place
        if k not in _SCORE:
            pos = DIH[k](np.arange(5776).reshape(76, 76))[M]          # where each fixed dot sits in the image-side array
            _SCORE[k] = (pos, V[M].astype(bool), int(M.sum()))
        pos, val, n = _SCORE[k]
        return ((d.reshape(-1)[pos] > 0) == val).sum() / max(n, 1)
    b = DIH[k]((d > 0).astype(np.uint8)); m = DIH[k](valid) & M
    return ((b == V) & m).sum() / max(m.sum(), 1)


class _Quick:
    """Scores a block at trial corners while its place is being fitted, reading only the dots that count.
    The score looks at the 514 fixed dots of a block, yet a full reading samples all 5776 to get each dot's local
    threshold (the mean of its neighbourhood). Between two trials a fraction of a dot apart that threshold hardly
    moves: it is taken from one full reading (the base) and the trials sample the fixed dots alone. The base is
    renewed at every change of step, and the score returned at the end is always that of a full reading."""
    def __init__(self, s, k):
        self.s = s; self.k = k; M, V = template()
        if k not in _SCORE:
            pos = DIH[k](np.arange(5776).reshape(76, 76))[M]; _SCORE[k] = (pos, V[M].astype(bool), int(M.sum()))
        self.pos, self.val, self.n = _SCORE[k]; self.rows = self.pos // 76; self.cols = self.pos % 76; self.mu = None

    def sample(self, C):
        """values of the fixed dots at corners C, and which of them lie inside the image"""
        H = cv2.getPerspectiveTransform(SRC, np.float32(C))
        n = (H[:, 0:1] * U)[:, self.cols] + (H[:, 1:2] * U + H[:, 2:3])[:, self.rows]
        x = (n[0] / n[2]).astype(np.float32)[None, :]; y = (n[1] / n[2]).astype(np.float32)[None, :]
        v = cv2.remap(self.s, x, y, cv2.INTER_LINEAR)[0]
        if _inside(C, self.s.shape): return v, None
        return v, ((y > 1.5) & (y < self.s.shape[0] - 2.5) & (x > 0) & (x < self.s.shape[1] - 1))[0]

    def base(self, C):
        """full reading at C: its exact score, and the thresholds for the trials around it"""
        d, valid = dots(self.s, C); v, inside = self.sample(C)
        self.mu = v - d.reshape(-1)[self.pos]
        self.ok = None if valid is _ALL else valid.reshape(-1)[self.pos]       # block cut by the edge: the dots that had a threshold
        return score(d, valid, self.k)

    def score(self, C):
        v, inside = self.sample(C); hit = (v - self.mu > 0) == self.val
        if inside is None and self.ok is None: return hit.sum() / self.n
        m = self.ok if inside is None else inside if self.ok is None else (inside & self.ok)
        return (hit & m).sum() / max(int(m.sum()), 1)


def fit(s, C, k, steps):
    Q = _Quick(s, k); cur = Q.base(C); at = C
    for st in steps:
        if C is not at: cur = Q.base(C); at = C
        for _ in range(4):
            imp = False
            for i in range(4):
                for j in range(2):
                    for dd in (-st, st):
                        C2 = C.copy(); C2[i, j] += dd; sc = Q.score(C2)
                        if sc > cur: cur, C, imp = sc, C2, True
            if not imp: break
    return (cur if C is at else score(*dots(s, C), k)), C


def fit_shift(s, C, k, steps):
    """like fit, but moves the four corners together: from one image to the next a block mostly shifts, so this
    finds its place with a quarter of the evaluations; the corners are refined afterwards"""
    Q = _Quick(s, k); cur = Q.base(C); at = C
    for st in steps:
        if C is not at: cur = Q.base(C); at = C
        for _ in range(6):
            imp = False
            for j in range(2):
                for dd in (-st, st):
                    C2 = C.copy(); C2[:, j] += dd; sc = Q.score(C2)
                    if sc > cur: cur, C, imp = sc, C2, True
            if not imp: break
    return (cur if C is at else score(*dots(s, C), k)), C


def pack(fx):
    g = np.zeros((19, 38), np.uint8)
    for bit in range(8):
        col, row = bit // 4, bit % 4; g |= (fx[row::4, col::2].astype(np.uint8) << bit)
    return g


def conf(d):
    m = np.abs(d) / (d.std() + 1e-9); c = np.full((19, 38), np.inf)
    for bit in range(8):
        col, row = bit // 4, bit % 4; c = np.minimum(c, m[row::4, col::2])
    return c.astype(np.float32)


def _clean(G, C):
    from . import blocks
    gc, ok, iok, er = blocks.correct(G.copy(), C)
    return ok == 8 and iok == 3


def _number(g, c):
    """audio block number of a fully consistent audio block, else None"""
    from . import blocks
    gc, ok, iok, er = blocks.correct(g.copy(), c)
    if ok < 8 or iok < 3: return None
    w = blocks.dewhiten(blocks.frame_words(gc, 235))
    if (int(w[1]) >> 8) not in (9, 11) or int(w[0]) not in (0x0000, 0x4000, 0x8000): return None
    raw = blocks.frame_words(gc, 235)
    return ((int(raw[218]) >> 8 & 3) << 16) | ((int(raw[218]) & 0xFF) << 8) | (int(raw[219]) & 0xFF)


def single_block(s):
    """An image cropped on ONE block (no perforation to go by): the block is searched for directly, with the dots
    that are the same in every block. -> (grid 19x38, confidence) of the best read, or None."""
    from . import blocks
    h, w = s.shape; best = None
    for k in range(8):
        for f in np.arange(0.03, 0.161, 0.015):                        # margin around the block, as a share of the image
            for dx in (-0.02, 0.0, 0.02):
                for dy in (-0.02, 0.0, 0.02):
                    x0, x1 = (f + dx) * w, (1 - f + dx) * w; y0, y1 = (f + dy) * h, (1 - f + dy) * h
                    C = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], np.float32); q = score(*dots(s, C), k)
                    if best is None or q > best[0]: best = (q, k, C)
    if best[0] < 0.55: return None
    sc = min(h, w) / 480.0
    q, C = fit(s, best[2], best[1], (6 * sc, 3 * sc, 1.5 * sc, .75 * sc, .4 * sc, .2 * sc)); k = best[1]; cands = []
    if q < 0.8: return None                                            # the fixed dots are not there: not a block
    for sh, sig, win in READS:
        d, valid = dots(s, C, sh, sig, win); G = pack(DIH[k]((d > 0).astype(np.uint8))); cf = conf(DIH[k](d).copy())
        if blocks.audio_bits(G.copy(), cf) is not None: return G, cf
        cands.append((int((G[11, COLS] != TXT).sum()), G, cf))
    e, G, cf = min(cands, key=lambda t: t[0])
    return G, cf


STITCH_MIN = 0.9        # a join whose fixed dots match less than this is not worth a correction attempt


def _pairs(rb, rt):
    """the reads of the two halves of a cut block, paired. Each half was read at one or several places, with the
    same list of sharpening settings at each: same place and same sharpening first, then the other combinations
    of places."""
    (pb, sb), (pt, st) = rb, rt; n = len(sb) // pb
    order = sorted(((i, j) for i in range(pb) for j in range(pt)), key=lambda ij: (ij[0] != ij[1], ij[0] + ij[1]))
    return [(sb[i * n + k], st[j * n + k]) for i, j in order for k in range(n)]


class Reader:
    def __init__(self, orient=None, fast=True, halves=True, off=None, qref=None):
        self.K = orient; self.fast = fast; self.halves = halves      # halves: keep the blocks cut at the edges, to join them later
        self.off = off; self.out = []; self.partial = {}
        # qref: the fit quality these images usually reach (0.99 on a good scan, 0.96 on some photographs). A quick
        # fit is accepted when it comes close to it; a fixed bar would send every block of a softer source to the
        # full search, which costs ten times more.
        self.qref = qref; self.qs = []; self.nquick = 0; self.nfull = 0
        self.cover = []
        self.nperf = 0; self.bestq = 0.0      # frames where perforations were seen; best match of the fixed pattern in a full search
        self.memo = {}          # grid bytes -> (decoded audio block or None, block fully consistent): a block is corrected once

    def check(self, G, cf):
        """corrects this read once and remembers the result. -> True if the block is fully consistent"""
        from . import blocks
        key = G.tobytes()
        if key not in self.memo:
            info = {}; b = blocks.audio_bits(G.copy(), cf, info); self.memo[key] = (b, bool(info.get('clean')))
        return self.memo[key][1]

    def result(self, G, cf):
        """the decoded audio block of this read (None if it is not a consistent audio block)"""
        self.check(G, cf); return self.memo[G.tobytes()][0]

    def pick(self, s, C, cache=None):
        """several sharpening settings; keeps the first whose block is fully consistent (not in fast mode),
        else the one that reads the fixed text best"""
        cands = []
        for sh, sig, win in READS:
            d, valid = dots(s, C, sh, sig, win, cache); G = pack(DIH[self.K]((d > 0).astype(np.uint8))); dd = DIH[self.K](d).copy()
            e = int((G[11, COLS] != TXT).sum()); cands.append((e, G, dd))
            if e == 0 and (self.fast or self.check(G, conf(dd))): return cands[-1]      # reads perfectly: no need to try the others
        cands.sort(key=lambda t: t[0])
        if not self.fast:
            for e, G, dd in cands:
                if e and self.check(G, conf(dd)): return e, G, dd
        return cands[0]

    def perforations(self, s):
        """-> (centres of the perforations in order along the film, unit vector along the film), or None.
        Free of scale, of orientation and of framing: the perforations are the bright blobs shaped like rounded
        rectangles, all of the same size, lying on one line. They are looked for on a reduced copy of the image."""
        f = max(1, int(min(s.shape) // 500)); small = s[::f, ::f]
        k = max(3, int(0.02 * min(small.shape))); ker = np.ones((k, k), np.uint8)
        p97, top = (float(x) for x in np.percentile(small, [97, 99.5]))      # both levels in one pass over the image
        def at(level):
            th = cv2.morphologyEx((small > level).astype(np.uint8), cv2.MORPH_OPEN, ker)
            cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); c = []
            for ct in cs:
                area = cv2.contourArea(ct); (cx, cy), (w, h), _ = cv2.minAreaRect(ct); lo, hi = min(w, h), max(w, h)
                if lo > 0.02 * max(small.shape) and area > 0.75 * w * h and 1.1 < hi / lo < 1.9: c.append((area, cx, cy))
            if len(c) < 2: return None
            ref = np.median(sorted(x[0] for x in c)[-3:])             # area of a whole perforation
            P = np.array([[x[1], x[2]] for x in c if 0.6 * ref < x[0] < 1.5 * ref]) * f + (f - 1) / 2
            if len(P) < 2: return None
            d = P - P.mean(0); u = np.linalg.svd(d, full_matrices=False)[2][0]        # direction of the film
            if (abs(u[1]) >= abs(u[0]) and u[1] < 0) or (abs(u[1]) < abs(u[0]) and u[0] < 0): u = -u
            P = P[np.argsort(P @ u)]
            if len(P) > 2:                                            # drop blobs that are not on the line
                v = np.array([u[1], -u[0]]); off = (P - np.median(P, 0)) @ v; step = np.median(np.diff(P @ u))
                P = P[np.abs(off) < 0.3 * step]
            return (P, u) if len(P) >= 2 else None
        # The perforations are as bright as the light behind the film, in general the brightest thing in the image.
        # When the light is uneven, or a bright area is left unmasked beside the film, they are darker than the
        # brightest part: lower levels are then tried, and the one showing the most perforations in line is kept.
        best = at(p97 * 0.9)
        if best is not None and len(best[0]) >= 3: return best
        for frac in (0.85, 0.75, 0.65, 0.55, 0.45, 0.35):
            r = at(frac * top)
            if r is not None and (best is None or len(r[0]) > len(best[0])): best = r
        return best

    def frame(self, fi, s, seen=None):
        """s: float32 grayscale image holding the SR-D track, in any framing (the film may run in any direction).
        seen: audio block numbers already decoded (from the previous images); a block that carries one of them is
        located but not read again. -> number of whole blocks found in this frame"""
        cache = {}
        res = self.perforations(s)
        if res is None: return 0
        P, u = res; v = np.array([u[1], -u[0]])                      # u along the film, v across it
        self.nperf += 1
        gaps = np.diff(P @ u); pitch = float(np.median(gaps)); sc = pitch / 518.0      # sc = 1 for a 4K scan of whole frames
        side = pitch / 4.75 * 2.45; hs = side / 2
        corners = lambda c: np.array([c - v * hs - u * hs, c + v * hs - u * hs, c - v * hs + u * hs, c + v * hs + u * hs])
        Hh, Ww = s.shape
        inside = lambda c: bool(((corners(c)[:, 0] > 2) & (corners(c)[:, 0] < Ww - 3) & (corners(c)[:, 1] > 2) & (corners(c)[:, 1] < Hh - 3)).all())
        good = []; offs = []
        # a block sits between two perforations; also the one before the first and the one after the last, when
        # the image shows them whole (photographs of the track are often cut there)
        cents = [(P[i] + P[i + 1]) / 2 for i in range(len(P) - 1) if abs(gaps[i] - pitch) < 0.15 * pitch]
        if inside(P[0] - u * pitch / 2): cents.insert(0, P[0] - u * pitch / 2)
        if inside(P[-1] + u * pitch / 2): cents.append(P[-1] + u * pitch / 2)
        if not cents: return 0
        if not self.halves:                                           # work on the part of the image that holds the blocks
            allc = np.concatenate([corners(c) for c in cents]); m = 0.25 * pitch
            x0, y0 = max(0, int(allc[:, 0].min() - m)), max(0, int(allc[:, 1].min() - m))
            s = s[y0:int(allc[:, 1].max() + m) + 1, x0:int(allc[:, 0].max() + m) + 1]; cents = [c - [x0, y0] for c in cents]
        for c0 in cents:
            C0 = corners(c0)
            q = -1; C = C0; bar = 0.95 if self.qref is None else min(0.95, self.qref - 0.02); quick = False
            if self.K is not None:
                for o in ([offs[-1]] if offs else []) + ([self.off] if self.off is not None else []):
                    q, C2 = fit_shift(s, C0 + o, self.K, (2 * sc, sc, .5 * sc))
                    if 0.8 < q < (self.qref or 0.97) - 0.006: q, C2 = fit(s, C2, self.K, (.5 * sc, .25 * sc))     # corners, only when needed
                    if q > bar: C = C2; quick = True; break
            def search():
                """the block's place from scratch: every orientation still possible, a grid of shifts and sizes"""
                ks = list(range(8)) if self.K is None else [self.K]; places = []; sco = []
                for ds in np.arange(-8, 9, 4) * sc:
                    for dy in np.arange(-20, 21, 4) * sc:
                        for dx in np.arange(-20, 21, 4) * sc:
                            Cc = C0 + [dx, dy] + np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]) * ds / 2
                            dv = dots(s, Cc); places.append(Cc); sco.append([score(*dv, k) for k in ks])      # one reading serves every orientation
                sco = np.array(sco).T; ki, pi = np.unravel_index(int(np.argmax(sco)), sco.shape)           # first best, orientations in order
                best = (sco[ki, pi], ks[ki], places[pi])
                self.bestq = max(self.bestq, float(best[0]))
                if best[0] < 0.65: return None
                qf, Cf = fit(s, best[2], best[1], (6 * sc, 3 * sc, 1.5 * sc, .75 * sc, .4 * sc, .2 * sc))
                self.bestq = max(self.bestq, float(qf)); return qf, Cf, best[1]
            if not quick:
                self.nfull += 1; r = search()
                if r is None: continue
                q, C = r[0], r[1]
                if q > 0.93 and self.K is None: self.K = r[2]
            if q < 0.75 or self.K is None: continue      # loader packets lack the DOLBY SR*D text, hence a lower fit
            self.nquick += quick; dup = False
            if seen:                                              # block number as printed, read before any correction
                from . import blocks
                d0, _ = dots(s, C, *READS[0]); raw = blocks.frame_words(pack(DIH[self.K]((d0 > 0).astype(np.uint8))), 235)
                dup = (((int(raw[218]) >> 8 & 3) << 16) | ((int(raw[218]) & 0xFF) << 8) | (int(raw[219]) & 0xFF)) in seen
            if not dup:
                e, G, d = self.pick(s, C, cache)
                if quick and not self.fast and not self.check(G, conf(d)):       # did not decode: fit the corners properly, then
                    for attempt in (0, 1):                                        # search from scratch, and read again
                        if attempt == 0: q2, C2 = fit(s, C, self.K, (.5 * sc, .25 * sc, .12 * sc))
                        else:
                            r = search(); self.nfull += 1
                            if r is None: break
                            q2, C2 = r[0], r[1]
                        e2, G2, d2 = self.pick(s, C2, cache)
                        if self.check(G2, conf(d2)): q, C, e, G, d = q2, C2, e2, G2, d2; break
                self.out.append((fi, 0, q, G, conf(d)))
            good.append(C)
            if q > min(0.93, bar): offs.append(C - C0)
            if q > 0.9: self.qs.append(float(q)); self.qref = float(np.median(self.qs[-40:]))
        if offs: self.off = np.median(offs, 0)
        good.sort(key=lambda C: C[:, 1].mean())
        if self.halves and abs(u[1]) > 0.98 and len(good) >= 2:      # blocks cut at the top and at the bottom of the frame
            steps = np.round(np.diff([C[:, 1].mean() for C in good]) / pitch).clip(1)
            D = np.mean([(good[t + 1] - good[t]) / steps[t] for t in range(len(good) - 1)], 0)
            if not self.fast:
                # careful reading. The cut blocks are placed by extending the row of whole blocks, so the corners of
                # those are fitted finely first. Then each half is read at three places (two in a quick reading): moved as a whole, keeping the
                # shape of its neighbours (corners that fall outside the image cannot wander); fitted freely; and
                # fitted freely from the first of those.
                good = [fit(s, C, self.K, (.5 * sc, .25 * sc, .12 * sc))[1] for C in good]
                D = np.mean([(good[t + 1] - good[t]) / steps[t] for t in range(len(good) - 1)], 0)
            for name, Cp in (('top', good[0] - D), ('bot', good[-1] + D)):
                q, Cr = fit(s, Cp.copy(), self.K, (1.5 * sc, .6 * sc, .25 * sc))
                qr, Crr = fit_shift(s, Cp.copy(), self.K, (1.5 * sc, .6 * sc, .25 * sc, .12 * sc)); q = max(q, qr)
                places = [Crr, Cr] if self.fast else [Crr, Cr, fit(s, Crr.copy(), self.K, (.5 * sc, .25 * sc))[1]]      # quick reading: two places, at no cost in time
                reads = []
                for Cx in places:
                    for sh, sig, win in ((3, 2, 25), (0, 1, 15), (2, 2, 25)) if self.fast else ((3, 2, 25), (0, 1, 15), (2, 2, 25), (5, 3, 25), (8, 3, 35)):
                        d, valid = dots(s, Cx, sh, sig, win, cache); reads.append((DIH[self.K](d).astype(np.float32), DIH[self.K](valid).copy()))
                reads = (len(places), reads)
                self.partial[(fi, name)] = (q, reads)
        return len(good)

    def stitched(self):
        """joins the halves of the blocks cut between two frames. -> records of the blocks recovered"""
        full = [o for o in self.out if o[1] == 0]; res = []
        nums = {}
        for fi, kd, q, G, C in full:
            n = _number(G, C)
            if n is not None: nums.setdefault(fi, []).append(n)
        have = {n for v in nums.values() for n in v}
        for fi in sorted({f for f, sd in self.partial if sd == 'bot'}):
            if (fi + 1, 'top') not in self.partial: continue
            qb, rb = self.partial[(fi, 'bot')]; qt, rt = self.partial[(fi + 1, 'top')]
            if (rb[1][0][1] | rt[1][0][1]).mean() < 0.85: continue
            near = [m for f in (fi, fi + 1) for m in nums.get(f, [])]
            for (db, vb), (dt, vt) in _pairs(rb, rt):               # same sharpening on both sides
                na = np.where(vb, db / (db[vb].std() + 1e-9), 0); nb = np.where(vt, dt / (dt[vt].std() + 1e-9), 0)
                d = np.where(np.abs(na) >= np.abs(nb), na, nb); G = pack((d > 0).astype(np.uint8)); C = conf(d)
                n = _number(G, C)
                if n is None: continue
                if n in have: break                                                  # already read
                if near and min(abs(n - m) for m in near) > 8: continue               # unrelated number
                res.append((fi + 1, 1, min(qb, qt), G, C)); have.add(n); break
        return res

    def decode(self, stitch=True):
        """corrects every block once. -> list of (frame, kind, audio block dict from blocks.audio_bits)"""
        from . import blocks
        res = []; nums = {}; have = set()
        for fi, kd, q, G, C in self.out:
            b = self.result(G, C)
            if b is None: continue
            res.append((fi, 0, b)); nums.setdefault(fi, []).append(b['audio_block']); have.add(b['audio_block'])
        if stitch:
            for fi in sorted({f for f, sd in self.partial if sd == 'bot'}):
                if (fi + 1, 'top') not in self.partial: continue
                qb, rb = self.partial[(fi, 'bot')]; qt, rt = self.partial[(fi + 1, 'top')]
                self.cover.append(float((rb[1][0][1] | rt[1][0][1]).mean()))      # how much of the cut block the two images show
                if self.cover[-1] < 0.85: continue
                near = [m for f in (fi, fi + 1) for m in nums.get(f, [])]
                M, V = template(); cands = []
                for (db, vb), (dt, vt) in _pairs(rb, rt):
                    na = np.where(vb, db / (db[vb].std() + 1e-9), 0); nb = np.where(vt, dt / (dt[vt].std() + 1e-9), 0)
                    d = np.where(np.abs(na) >= np.abs(nb), na, nb)
                    cands.append((float((((d > 0) == V) & M).sum() / M.sum()), len(cands), d))
                # Correcting a block costs far more than reading it. The joins are tried best first, judged on the
                # dots that are the same in every block, and a join that gets those wrong (a piece one row off) is
                # not tried at all.
                cands.sort(key=lambda t: (-t[0], t[1]))
                tried = set()
                for m, _, d in cands:
                    if m < STITCH_MIN: break
                    G = pack((d > 0).astype(np.uint8)); key = G.tobytes()
                    if key in tried: continue                    # two placements often give the very same dots: corrected once
                    tried.add(key); b = blocks.audio_bits(G, conf(d))
                    if b is None: continue
                    if b['audio_block'] in have: break                                  # already read
                    if near and min(abs(b['audio_block'] - m) for m in near) > 8: continue     # unrelated number: a wrong correction, try the next read
                    res.append((fi + 1, 1, b)); have.add(b['audio_block']); break
        return res

    def records(self, stitch=True):
        full = [o for o in self.out if o[1] == 0]
        return sorted(full + (self.stitched() if stitch else []), key=lambda o: (o[0], o[1]))
