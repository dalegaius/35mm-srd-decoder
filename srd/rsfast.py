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


# ---- the same decoder, compiled, when Numba is installed (optional: without it the code above is used) ----
try:
    import numba as _nb
except Exception:                                    # not installed, or not usable on this Python
    _nb = None

if _nb is not None:
    _EXPA = np.array(EXP, np.int64); _LOGA = np.array(LOG, np.int64)

    @_nb.njit(cache=True)
    def _kernel(m, nsym, fcr, er, E, L, out):
        """m: uint8 word (erased bytes already zeroed). out: receives the corrected word.
        -> number of positions corrected, 0 if the word was clean, -1 if it cannot be corrected"""
        n = m.shape[0]
        S = np.zeros(nsym, np.int64); anyS = False
        for j in range(nsym):
            acc = 0; p = (j + fcr) % 255
            for i in range(n):                          # Horner: first byte = highest degree
                if acc: acc = E[L[acc] + p]
                acc ^= m[i]
            S[j] = acc
            if acc: anyS = True
        for i in range(n): out[i] = m[i]
        if not anyS: return 0
        e = er.shape[0]
        lam = np.zeros(nsym + 3, np.int64); lam[0] = 1; nl = 1
        for q in range(e):
            lx = (n - 1 - er[q]) % 255
            for i in range(nl, 0, -1):
                if lam[i - 1]: lam[i] ^= E[L[lam[i - 1]] + lx]
            nl += 1
        B = np.zeros(2 * nsym + 4, np.int64); nB = nl
        for i in range(nl): B[i] = lam[i]
        T = np.zeros(2 * nsym + 4, np.int64); lam2 = np.zeros(2 * nsym + 4, np.int64)
        for i in range(nl): lam2[i] = lam[i]
        Lc = e
        for r in range(e, nsym):
            d = 0
            for i in range(min(nl, r + 1)):
                a = lam2[i]; b = S[r - i]
                if a and b: d ^= E[L[a] + L[b]]
            for i in range(nB, 0, -1): B[i] = B[i - 1]
            B[0] = 0; nB += 1
            if d:
                ld = L[d]; nT = max(nl, nB)
                for i in range(nT): T[i] = lam2[i] if i < nl else 0
                for i in range(nB):
                    if B[i]: T[i] ^= E[L[B[i]] + ld]
                if 2 * Lc <= r + e:
                    inv = 255 - ld
                    for i in range(nl): B[i] = E[L[lam2[i]] + inv] if lam2[i] else 0
                    nB = nl; Lc = r + 1 - Lc + e
                for i in range(nT): lam2[i] = T[i]
                nl = nT
        while nl > 1 and lam2[nl - 1] == 0: nl -= 1
        deg = nl - 1
        if deg != Lc or 2 * (deg - e) + e > nsym + 1: return -1
        pos = np.zeros(deg + 1, np.int64); npos = 0
        for p in range(n):
            li = (255 - (n - 1 - p) % 255) % 255; acc = 0; k = 0
            for i in range(nl):
                c = lam2[i]
                if c: acc ^= E[L[c] + k]
                k += li
                if k >= 255: k -= 255
            if acc == 0:
                if npos >= deg: return -1
                pos[npos] = p; npos += 1
        if npos != deg: return -1
        for q in range(e):
            found = False
            for t in range(npos):
                if pos[t] == er[q]: found = True
            if not found: return -1
        changed = 0
        om = np.zeros(nsym, np.int64)
        for i in range(nl):
            a = lam2[i]
            if a:
                la = L[a]
                for j in range(nsym - i):
                    b = S[j]
                    if b: om[i + j] ^= E[la + L[b]]
        for t in range(npos):
            p = pos[t]; lx = (n - 1 - p) % 255; li = (255 - lx) % 255
            num = 0; k = 0
            for i in range(nsym):
                c = om[i]
                if c: num ^= E[L[c] + k]
                k += li
                if k >= 255: k -= 255
            den = 0; l2 = (2 * li) % 255; k = 0
            for i in range(1, nl, 2):
                c = lam2[i]
                if c: den ^= E[L[c] + k]
                k += l2
                if k >= 255: k -= 255
            if den == 0: return -1
            if num:
                out[p] ^= E[(L[num] + 255 - L[den] + ((lx * (1 - fcr)) % 255 + 255) % 255) % 255]; changed += 1
        for j in range(nsym):                            # the result must be a codeword
            acc = 0; p = (j + fcr) % 255
            for i in range(n):
                if acc: acc = E[L[acc] + p]
                acc ^= out[i]
            if acc: return -1
        return changed

    _decode_py = decode

    def decode(cw, nsym, fcr, erase_pos=None):
        m = np.frombuffer(bytes(cw), np.uint8)
        er = np.array(list(erase_pos), np.int64) if erase_pos else np.zeros(0, np.int64)
        if len(er) > nsym: raise Failed('too many erasures')
        if len(er): m = m.copy(); m[er] = 0
        out = np.empty(len(m), np.uint8); r = _kernel(m, nsym, fcr, er, _EXPA, _LOGA, out)
        if r < 0: raise Failed('cannot be corrected')
        return out.tobytes(), int(r)

    _syn_py = syndromes

    @_nb.njit(cache=True)
    def _syn_kernel(m, nsym, fcr, E, L):
        S = np.zeros(nsym, np.int64)
        for j in range(nsym):
            acc = 0; p = (j + fcr) % 255
            for i in range(m.shape[0]):
                if acc: acc = E[L[acc] + p]
                acc ^= m[i]
            S[j] = acc
        return S

    def syndromes(m, nsym, fcr):
        return _syn_kernel(np.ascontiguousarray(m, np.uint8), nsym, fcr, _EXPA, _LOGA).tolist()


def compiled():
    """True if the compiled decoder is in use. The first call compiles it (a few seconds, once per computer: the
    result is kept on disk), so it is made before the reading processes start rather than in each of them."""
    if _nb is None: return False
    try:
        decode(bytes(87), 20, 120); syndromes(np.zeros(87, np.uint8), 20, 120); return True
    except Exception:
        return False
