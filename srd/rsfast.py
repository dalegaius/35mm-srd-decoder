"""Reed-Solomon decoding over GF(256) for the two codes of an SR-D block, RS(87,67) and RS(177,157), with errors
and erasures. Same field and same conventions as the general library used before (primitive polynomial 0x187,
generator 2, first consecutive root 120, first byte = highest degree), and the same answers: a word either
decodes to the same bytes or fails in both. It is written for these two codes only, with tables instead of one
function call per multiplication, which makes it several times faster.

Polynomials are lists, lowest degree first.
"""
import numpy as np

PRIM = 0x187
EXP = [0] * 510; LOG = [0] * 256
_x = 1
for _i in range(255):
    EXP[_i] = _x; LOG[_x] = _i
    _x <<= 1
    if _x & 0x100: _x ^= PRIM
for _i in range(255, 510): EXP[_i] = EXP[_i - 255]
_EXP = np.array(EXP[:255], np.uint8); _LOG = np.array(LOG, np.int32)
_POW = {}                       # (n, nsym, fcr) -> exponents for the syndromes; (n,) -> exponents for the root search


class Failed(Exception):
    pass


def syndromes(m, nsym, fcr):
    """m: uint8 array, first byte = highest degree -> list of nsym syndromes S_j = c(alpha^(j + fcr))"""
    key = (len(m), nsym, fcr)
    if key not in _POW:
        _POW[key] = ((np.arange(nsym)[:, None] + fcr) * (len(m) - 1 - np.arange(len(m)))[None, :]) % 255
    v = _EXP[(_LOG[m][None, :] + _POW[key]) % 255]; v[:, m == 0] = 0
    return np.bitwise_xor.reduce(v, axis=1).tolist()


def decode(cw, nsym, fcr, erase_pos=None):
    """cw: bytes-like, the whole codeword. erase_pos: indexes of the bytes known to be unreliable.
    -> (corrected codeword as bytes, number of bytes changed). Raises Failed if it cannot be corrected."""
    m = np.frombuffer(bytes(cw), np.uint8); n = len(m)
    er = list(erase_pos) if erase_pos else []
    if len(er) > nsym: raise Failed('too many erasures')
    if er:
        m = m.copy(); m[er] = 0                          # an erased byte counts as zero, as in the general library
    S = syndromes(m, nsym, fcr)
    if not any(S): return bytes(m), 0
    E, L = EXP, LOG
    # erasure locator: product of (1 + X x), X = alpha^(n - 1 - position)
    lam = [1]
    for p in er:
        lx = (n - 1 - p) % 255; new = lam + [0]
        for i in range(len(lam)):
            if lam[i]: new[i + 1] ^= E[L[lam[i]] + lx]
        lam = new
    e = len(er); B = lam[:]; Lc = e
    # Berlekamp-Massey, started from the erasure locator
    for r in range(e, nsym):
        d = 0
        for i in range(min(len(lam), r + 1)):
            a = lam[i]; b = S[r - i]
            if a and b: d ^= E[L[a] + L[b]]
        B = [0] + B
        if d:
            ld = L[d]; T = lam[:] + [0] * max(0, len(B) - len(lam))
            for i in range(len(B)):
                if B[i]: T[i] ^= E[L[B[i]] + ld]
            if 2 * Lc <= r + e:
                inv = 255 - ld; B = [E[L[a] + inv] if a else 0 for a in lam]; Lc = r + 1 - Lc + e
            lam = T
    while len(lam) > 1 and lam[-1] == 0: lam.pop()
    deg = len(lam) - 1
    if deg != Lc or 2 * (deg - e) + e > nsym + 1: raise Failed('too many errors')      # one over the bound is let through, as the general library does; the caller has its own, stricter rule
    # roots: positions p where lam(X^-1) = 0
    key = (n, len(lam))
    if key not in _POW:
        _POW[key] = (np.arange(len(lam))[:, None] * ((255 - (n - 1 - np.arange(n)) % 255) % 255)[None, :]) % 255
    la = np.array(lam, np.int32); nz = la != 0
    v = _EXP[(_LOG[la][:, None] + _POW[key]) % 255]; v[~nz, :] = 0
    pos = np.flatnonzero(np.bitwise_xor.reduce(v, axis=0) == 0).tolist()
    if len(pos) != deg: raise Failed('locator does not split')
    if any(p not in pos for p in er): raise Failed('erasure not a root')
    # evaluator omega = S * lam mod x^nsym ; magnitudes by Forney
    om = [0] * nsym
    for i in range(len(lam)):
        a = lam[i]
        if not a: continue
        la_ = L[a]
        for j in range(nsym - i):
            b = S[j]
            if b: om[i + j] ^= E[la_ + L[b]]
    out = m.copy(); changed = 0
    for p in pos:
        lx = (n - 1 - p) % 255; li = (255 - lx) % 255            # X = alpha^lx, X^-1 = alpha^li
        num = 0; k = 0
        for c in om:
            if c: num ^= E[(L[c] + k) % 255]
            k = (k + li) % 255
        den = 0; k = 0                                           # derivative: odd-degree terms only
        for i in range(1, len(lam), 2):
            c = lam[i]
            if c: den ^= E[(L[c] + (i - 1) * li) % 255]
        if not den: raise Failed('zero derivative')
        if num:
            mag = E[(L[num] + 255 - L[den] + lx * (1 - fcr)) % 255]
            out[p] ^= mag; changed += 1
    if any(syndromes(out, nsym, fcr)): raise Failed('not a codeword')
    return bytes(out), changed
