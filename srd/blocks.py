"""Block level: 19x38 byte grid -> RS correction -> frame words -> de-whitening.

Grid format: 722 bytes per block, row-major 19 rows x 38 columns, as written by
davidferguson/dolby-srd srd-recognize (fixels 2 wide x 4 high per byte, column-major, LSB first).
"""
import numpy as np, reedsolo as rs
from . import layout, rsfast


class tables:                      # the symbol layout comes from rules (srd/layout.py), not from a table
    @staticmethod
    def load():
        outer, inner = layout.build()
        return {'outer': outer.reshape(-1), 'inner': inner.reshape(-1)}

rs.init_tables(prim=0x187, generator=2, c_exp=8)

# Syndromes are what the pure-Python Reed-Solomon code spends most of its time on: every decoding computes them
# several times, one multiplication at a time. Same result with numpy, about twenty times faster. reedsolo looks
# the function up by name each time it needs it, so replacing it here speeds up its own decoder as well.
_GF_EXP = np.array(list(rs.gf_exp[:255]), np.uint8); _GF_LOG = np.array(list(rs.gf_log[:256]), np.int32)
_SYN_POW = {}; _rs_syndromes = rs.rs_calc_syndromes
def _fast_syndromes(msg, nsym, fcr=0, generator=2):
    if generator != 2: return _rs_syndromes(msg, nsym, fcr, generator)
    m = np.frombuffer(bytes(msg), np.uint8); key = (len(m), nsym, fcr)
    if key not in _SYN_POW:
        _SYN_POW[key] = ((np.arange(nsym)[:, None] + fcr) * (len(m) - 1 - np.arange(len(m)))[None, :]) % 255
    v = _GF_EXP[(_GF_LOG[m][None, :] + _SYN_POW[key]) % 255]; v[:, m == 0] = 0
    return [0] + np.bitwise_xor.reduce(v, axis=1).tolist()
rs.rs_calc_syndromes = _fast_syndromes
_addr = lambda a: ((int(a) - 1) // 38, (int(a) - 1) % 38)

GIVE_UP = -1       # first round: a block with at most this many outer codewords clean or correcting by themselves is given up (-1: never; 0 saves a third of the time of a block that fails and loses a few blocks in a hundred on a damaged scan)
ERASURE_STEP = 2      # erasure counts tried: 2, 4, ... ; set to 4 for speed on large batches

def _decode_cw(cw, nsym, order=None, tried=False):
    """RS decode; on failure, retry with the k least-confident symbols as erasures.
    A decode with k erasures and e further errors uses k + 2e of the nsym check symbols; what is left over is
    the only protection against a wrong answer (with k = nsym ANY word 'decodes'). So a result is accepted only
    if k + 2e <= nsym - 4, or if it is erasures-only with k <= nsym - 2."""
    if not tried:                 # tried: the caller has already found that it does not correct without erasures
        try:
            return rsfast.decode(cw, nsym, 120)[0], 0
        except rsfast.Failed:
            pass
    if order is not None:
        a = np.frombuffer(bytes(cw), np.uint8)
        for k in range(ERASURE_STEP, nsym - 1, ERASURE_STEP):
            er = [int(i) for i in order[:k]]
            try:
                full = rsfast.decode(cw, nsym, 120, er)[0]
            except rsfast.Failed:
                continue
            d = np.frombuffer(full, np.uint8) != a; d[er] = False; extra = int(d.sum())      # errors outside the erasures
            if k + 2 * extra <= nsym - 4 or (extra == 0 and k <= nsym - 2):
                return full, k
    return None, 0

def correct_single(grid, conf=None):
    """Outer RS(87,67) x 8, then inner RS(177,157) x 3. conf (19x38, optional): per-byte read
    confidence, used to retry failed codewords with erasures (idea and procedure by Mike).
    Returns (grid, outer_ok, inner_ok, erasures_used)."""
    t = tables.load(); g = grid.copy(); ok = 0; eras = 0
    c = None if conf is None else conf
    for k in range(8):
        offs = t['outer'][k * 87:(k + 1) * 87]; pos = [_addr(a) for a in offs]
        cw = bytearray(int(g[p]) for p in pos)
        order = None if c is None else sorted(range(87), key=lambda i: c[pos[i]])
        full, e = _decode_cw(cw, 20, order)
        if full is None: continue
        for p, b in zip(pos, full): g[p] = b
        ok += 1; eras += e
    iok = 0
    for cw_offs in t['inner'].reshape(3, 177):
        idx = [i for i, a in enumerate(cw_offs) if int(a)]
        pos = {i: _addr(cw_offs[i]) for i in idx}
        cw = bytearray(int(g[pos[i]]) if i in pos else 0 for i in range(177))
        if max(rs.rs_calc_syndromes(cw, 20, fcr=120, generator=2)) == 0:
            iok += 1; continue
        order = None if c is None else sorted(idx, key=lambda i: c[pos[i]])
        full, e = _decode_cw(cw, 20, order)
        if full is None: continue
        for i in idx: g[pos[i]] = full[i]
        iok += 1; eras += e
    return g, ok, iok, eras

def _syn0(cw):
    return max(rs.rs_calc_syndromes(cw, 20, fcr=120, generator=2)) == 0

_FAST = None
def all_clean(g):
    """True if the 8 outer and the 3 inner codewords of this grid all have zero syndromes. Computed with numpy
    in one go: a block read without error, the usual case, is then checked in a fraction of a millisecond instead
    of going through the pure-Python Reed-Solomon code."""
    global _FAST
    if _FAST is None:
        t = tables.load(); ex = np.array(list(rs.gf_exp[:255]), np.uint8); lg = np.array(list(rs.gf_log[:256]), np.int32)
        oi = t['outer'].reshape(8, 87).astype(np.int64) - 1                     # absent symbol -> -1, read as the last cell, as below
        ii = t['inner'].reshape(3, 177).astype(np.int64) - 1
        j = np.arange(20)[:, None] + 120
        _FAST = (ex, lg, oi, ii, (j * (86 - np.arange(87))[None, :]) % 255, (j * (176 - np.arange(177))[None, :]) % 255)
    ex, lg, oi, ii, p87, p177 = _FAST; f = g.reshape(-1)
    wo = f[oi]; wi = np.where(ii >= 0, f[np.maximum(ii, 0)], 0).astype(np.uint8)
    for w, pw in ((wo, p87), (wi, p177)):
        v = ex[(lg[w][:, None, :] + pw[None, :, :]) % 255]; v[np.broadcast_to((w == 0)[:, None, :], v.shape)] = 0
        if np.bitwise_xor.reduce(v, axis=2).any(): return False
    return True

def correct(grid, conf=None, rounds=3):
    """Product-code decoding: outer RS(87,67) x 8 and inner RS(177,157) x 3, repeated in turn. A codeword that
    decodes fixes its bytes (they become fully trusted), which lowers the error count of the codewords crossing
    it, so a block that fails a single outer+inner pass can still be recovered. conf (19x38, optional): per-byte
    read confidence; failed codewords are retried with their least-confident bytes as erasures.
    Returns (grid, outer_ok, inner_ok, erasures_used), where outer_ok / inner_ok count the codewords that are
    consistent ON THE FINAL GRID (see the end of the function): 8 and 3 together mean the whole block is
    self-consistent, which a miscorrected codeword cannot fake."""
    if all_clean(grid): return grid.copy(), 8, 3, 0          # read without error: nothing to correct
    ex, lg, oi, ii, p87, p177 = _FAST; g = grid.copy(); f = g.reshape(-1); eras = 0
    c = None if conf is None else np.array(conf, np.float32).copy(); cf = None if c is None else c.reshape(-1)
    present = [np.flatnonzero(ii[j] >= 0) for j in range(3)]                     # the symbols an inner codeword really has
    def o_cw(k): return f[oi[k]].astype(np.uint8)
    def i_cw(j): return np.where(ii[j] >= 0, f[np.maximum(ii[j], 0)], 0).astype(np.uint8)
    def syn0(w): return not any(rsfast.syndromes(w, 20, 120))
    for rnd in range(rounds):
        progress = False
        if rnd == 1 and sum(syn0(o_cw(k)) for k in range(8)) < 3: break     # hopeless block: do not insist
        # The outer codewords are taken in two passes: first those that are clean or correct by themselves, then
        # the others with erasures. In the first round, a block where not one of the eight is clean or corrects
        # by itself is beyond repair (on 1,270 blocks from real scans that ended up decoded, none was in that
        # case), and the erasure attempts, which are most of the cost of a block that fails, are not made.
        todo = []; good = 0
        for k in range(8):
            cw = o_cw(k)
            if syn0(cw): good += 1; continue
            try: full = rsfast.decode(cw, 20, 120)[0]
            except rsfast.Failed: todo.append(k); continue
            f[oi[k]] = np.frombuffer(full, np.uint8); good += 1
            if c is not None: cf[oi[k]] = np.inf
            progress = True
        if rnd == 0 and good <= GIVE_UP: break
        for k in todo:
            if c is None: continue
            cw = o_cw(k); full, e = _decode_cw(cw, 20, np.argsort(cf[oi[k]], kind='stable'), tried=True)
            if full is None: continue
            f[oi[k]] = np.frombuffer(full, np.uint8); cf[oi[k]] = np.inf
            eras += e; progress = True
        for j in range(3):
            cw = i_cw(j)
            if syn0(cw): continue
            idx = present[j]
            order = None if c is None else idx[np.argsort(cf[ii[j][idx]], kind='stable')]
            full, e = _decode_cw(cw, 20, order)
            if full is None: continue
            f[ii[j][idx]] = np.frombuffer(full, np.uint8)[idx]
            if c is not None: cf[ii[j][idx]] = np.inf
            eras += e; progress = True
        if not progress: break
    # Final consistency. The inner codewords must have zero syndromes. The outer codewords are checked with a
    # tolerance of 2 symbols each: on some prints a few header bytes (e.g. the case of the letters in the
    # 'DOLBY SR*D' text, used as flags) are written over inner-code symbols after inner encoding, so the inner
    # decoder legitimately restores them and the outer code then sees those bytes as differing.
    iok = sum(syn0(i_cw(j)) for j in range(3)); ok = 0
    for k in range(8):
        cw = o_cw(k)
        if syn0(cw): ok += 1; continue
        try:
            if rsfast.decode(cw, 20, 120)[1] <= 2: ok += 1
        except rsfast.Failed:
            pass
    return g, ok, iok, eras

def frame_words(g, n=217):
    """n 16-bit frame words, taken in turn from the 3 inner codewords (message symbols, pairs)."""
    t = tables.load()
    S = [[None if int(a) == 0 else int(g[_addr(a)]) for a in cw[:157]] for cw in t['inner'].reshape(3, 177)]
    off = (0, 0, 1)
    out = []
    for w in range(n):
        j, p = w % 3, w // 3
        i0, i1 = 2 * p + off[j], 2 * p + 1 + off[j]
        hi = S[j][i0] if i0 < 157 else None; lo = S[j][i1] if i1 < 157 else None
        out.append(((hi or 0) << 8) | (lo or 0))
    return np.array(out, np.uint32)

def dewhiten(words, seed=0xD944):
    key = (seed + np.arange(len(words), dtype=np.uint32) * 0x2777) & 0xFFFF
    return words ^ key

def block_number(g):
    lower, middle, upper = int(g[11, 25]), int(g[11, 27]), int(g[11, 26])
    return ((upper & 3) << 16) | (middle << 8) | lower, upper >> 2

def audio_bits(grid, conf=None, info=None):
    """-> dict(block, reel, version, bits) or None for non-audio / uncorrectable blocks.
    Blocks that needed erasures are kept only if all 11 codewords decode and the frame validates."""
    g, ok, iok, eras = correct(grid, conf)
    if info is not None: info['clean'] = (ok == 8 and iok == 3)      # for callers that try several reads of a block
    if ok < 8 or iok < 3: return None           # the whole block must be self-consistent (all 11 codewords)
    w = dewhiten(frame_words(g))
    if (w[1] >> 8) not in (9, 11) or w[0] not in (0x8000, 0x4000, 0x0000):
        return None
    bits = ((w[2:217, None] >> np.arange(15, -1, -1)) & 1).reshape(-1).astype(np.int8)
    if (w[1] >> 8) == 9:
        from . import ec9
        if not ec9.validate(bits): return None
    elif eras:
        from . import decoder
        if not decoder.validate(bits): return None
    bn, reel = block_number(g)
    raw = frame_words(g, 235)
    audio_no = ((int(raw[218]) >> 8 & 3) << 16) | ((int(raw[218]) & 0xFF) << 8) | (int(raw[219]) & 0xFF)
    return dict(block=bn, audio_block=audio_no, reel=reel, recovered=bool(eras), mode=int(w[0]), version=int(w[1] >> 8), bits=bits, inner_ok=iok, grid=g,
                fixed=int((np.asarray(g) != np.asarray(grid)).sum()))      # bytes the correction changed
