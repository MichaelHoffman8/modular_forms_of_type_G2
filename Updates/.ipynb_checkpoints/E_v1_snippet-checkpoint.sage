# ======================================================================================
# G2_FC_dict_E_v1  --  step 1: exact integer / numpy arithmetic on blocks of vectors
# Paste this whole block at the END of g2_motives_copy.sage (the original G2_FC_dict_E stays untouched).
# Same input (a_split_dict) and same output as G2_FC_dict_E.
# What changed:  the loop body is done for a whole block of vectors at once with int64 numpy arrays.
#   * every K = Q(i) constant is multiplied by a common denominator dX (for X) and dY (for Y),
#     so val' = dX*dY*val is a Gaussian integer (pair of int64 arrays);
#   * B, C, D are integers, computed first; rows whose key is not in the dictionary are dropped;
#   * the sums of val^m are done exactly with Python integers, then divided by (dX*dY)^m.
# ======================================================================================
import numpy as np
import math as _math
import time as _time

_E_V1_TIMING = {'convert': 0.0, 'arith': 0.0, 'powers': 0.0, 'rows': 0}

def _E_dn(q):
    d = q.denominator
    return int(d() if callable(d) else d)

def _E_parts(z, K0):
    l = K0(z).list()
    return QQ(l[0]), QQ(l[1])

def _E_den(flat, K0):
    d = 1
    for z in flat:
        a, b = _E_parts(z, K0)
        d = _math.lcm(d, _E_dn(a), _E_dn(b))
    return int(d)

def _E_int(q):
    if _E_dn(q) != 1:
        raise ValueError("non-integral value after scaling: %s" % (q,))
    return int(q)

def _E_arr(flat, K0, d, shape):
    re = []; im = []
    for z in flat:
        a, b = _E_parts(z, K0)
        re.append(_E_int(a * d)); im.append(_E_int(b * d))
    return (np.array(re, dtype=np.int64).reshape(shape), np.array(im, dtype=np.int64).reshape(shape))

def _E_real_arr(flat, K0, d, shape):
    re, im = _E_arr(flat, K0, d, shape)
    if np.any(im != 0):
        raise ValueError("expected a real constant but found a nonzero imaginary part")
    return re

def _E_side_consts(sc, pE, qs, Ms, K0):
    # sc: X[0],X[1],X[2];  pE: pair_E_X (27);  qs: vec_Xi_Q (3 lists of 8);  Ms: Xi_trilinear (3 lists of 64, row-major)
    flat = list(sc) + list(pE) + [z for q in qs for z in q] + [z for M in Ms for z in M]
    d = _E_den(flat, K0)
    return {'d': d, 's': _E_arr(sc, K0, d, (3,)), 'p': _E_arr(pE, K0, d, (27,)),
            'q': [_E_arr(q, K0, d, (8,)) for q in qs], 'M': [_E_arr(M, K0, d, (8, 8)) for M in Ms]}

def _E_bil(a, M, b):
    return ((a @ M) * b).sum(axis=1)

def _E_side_vals(W, c1, c2, c3, x1, v2, v3, nx1, nx2, nx3, S):
    # returns (E_re, E_im, T_re, T_im) = d * (X_E_T_sum, X_T_sharp_sum)  (resp. Y)
    E = (W @ S['p'][0], W @ S['p'][1])
    P0 = c2 * c3 - nx1
    P1 = c1 * c3 - nx2
    P2 = c1 * c2 - nx3
    out = []
    for part in (0, 1):
        s = S['s'][part]
        q1, q2, q3 = S['q'][0][part], S['q'][1][part], S['q'][2][part]
        M1, M2, M3 = S['M'][0][part], S['M'][1][part], S['M'][2][part]
        T = (s[0] * P0 + s[1] * P1 + s[2] * P2 - c1 * (x1 @ q1) - c2 * (v2 @ q2) - c3 * (v3 @ q3)
             + _E_bil(v2, M1, v3) + _E_bil(v3, M2, x1) + _E_bil(x1, M3, v2))
        out.append(T)
    return E[0], E[1], out[0], out[1]

_E_BASE = 4000000
_E_OFF = 1000000
def _E_code(B, C, D):
    return (B * _E_BASE + (C + _E_OFF)) * _E_BASE + (D + _E_OFF)

def _E_chunk(W, K, SX, SY, vcodes, acc, m_list):
    t0 = _time.perf_counter()
    W = np.ascontiguousarray(W, dtype=np.int64)
    N = W.shape[0]
    c1, c2, c3 = W[:, 0], W[:, 1], W[:, 2]
    x1, v2, v3 = W[:, 3:11], W[:, 11:19], W[:, 19:27]
    Q = K['Q']
    def half_quad(a):
        q = ((a @ Q) * a).sum(axis=1)
        if np.any(q & 1):
            raise ValueError("odd value of v*Q*v")
        return q // 2
    nx1, nx2, nx3 = half_quad(x1), half_quad(v2), half_quad(v3)
    # --- B, C, D (integers)
    Bn = W[:, 0:11] @ K['pB'] + (v2 + v3) @ K['bsp']
    Ci = 2 * (c1 * c2 + c2 * c3 + c3 * c1 - nx1) - 2 * (nx2 + nx3)
    Cr = -c1 * (x1 @ K['bp']) - c2 * (v2 @ K['bp']) - c3 * (v3 @ K['bp']) + _E_bil(v3, K['Mb'], x1) + _E_bil(x1, K['Mb'], v2) + _E_bil(v2, K['Mb'], v3)
    Cn = K['dC'] * Ci + Cr
    Di = c1 * (c2 * c3 - nx1) - c2 * nx2 - c3 * nx3
    Mx = (x1 @ K['T'].reshape(8, 64)).reshape(N, 8, 8)
    Dn = K['dT'] * Di + np.einsum('ni,nij,nj->n', v2, Mx, v3)
    for name, arr, dd in (('B', Bn, K['dB']), ('C', Cn, K['dC']), ('D', Dn, K['dT'])):
        if dd != 1 and np.any(arr % dd):
            raise ValueError("%s is not an integer for some vector" % name)
    B = Bn // K['dB']; Cc = Cn // K['dC']; D = Dn // K['dT']
    if max(np.abs(Cc).max(), np.abs(D).max()) >= _E_OFF:
        raise ValueError("C or D too large for the key packing")
    code = _E_code(B, Cc, D)
    mask = np.isin(code, vcodes)
    _E_V1_TIMING['arith'] += _time.perf_counter() - t0
    _E_V1_TIMING['rows'] += N
    if not mask.any():
        return
    # --- val' only for the rows that hit a key of the dictionary
    t0 = _time.perf_counter()
    idx = np.nonzero(mask)[0]
    Ws = W[idx]
    c1, c2, c3 = c1[idx], c2[idx], c3[idx]
    x1, v2, v3 = x1[idx], v2[idx], v3[idx]
    nx1, nx2, nx3 = nx1[idx], nx2[idx], nx3[idx]
    XEr, XEi, XTr, XTi = _E_side_vals(Ws, c1, c2, c3, x1, v2, v3, nx1, nx2, nx3, SX)
    YEr, YEi, YTr, YTi = _E_side_vals(Ws, c1, c2, c3, x1, v2, v3, nx1, nx2, nx3, SY)
    # overflow guard for the products
    mx = lambda *a: max(int(np.abs(z).max()) for z in a)
    if 2 * (mx(XEr, XEi) * mx(YTr, YTi) + mx(YEr, YEi) * mx(XTr, XTi)) * 2 >= 2 ** 62:
        raise OverflowError("val' may overflow int64 - this n needs the modular version")
    vre = XEr * YTr - XEi * YTi - (YEr * XTr - YEi * XTi)
    vim = XEr * YTi + XEi * YTr - (YEr * XTi + YEi * XTr)
    cs = code[idx]
    order = np.argsort(cs, kind='stable')
    css = cs[order]
    groups = np.split(order, np.flatnonzero(np.diff(css)) + 1)
    _E_V1_TIMING['arith'] += _time.perf_counter() - t0
    t0 = _time.perf_counter()
    m_set = set(m_list); maxm = max(m_list)
    for g in groups:
        r0 = g[0]
        key = (int(B[idx[r0]]), int(Cc[idx[r0]]), int(D[idx[r0]]))
        S = acc.setdefault(key, {})
        a = vre[g].astype(object); b = vim[g].astype(object)
        if 0 in m_set:
            e0 = S.setdefault(0, [0, 0]); e0[0] += len(g)
        pr, pi = a, b
        for e in range(1, maxm + 1):
            if e in m_set:
                ent = S.setdefault(e, [0, 0]); ent[0] += int(pr.sum()); ent[1] += int(pi.sum())
            if e < maxm:
                pr, pi = pr * a - pi * b, pr * b + pi * a
    _E_V1_TIMING['powers'] += _time.perf_counter() - t0

def _E_build_consts(X, Y, K0, pair_E_sharp, beta_vec, beta_star_vec, Q_gram, T_list):
    """Everything is built from the same Sage objects as in G2_FC_dict_E; returns (K, SX, SY, sXY)."""
    beta_pair = beta_vec * Q_gram
    beta_star_pair = beta_star_vec * Q_gram
    beta_tri = matrix_list_to_matrix(T_list, beta_vec)
    Tflat = [e for Mt in T_list for e in Mt.list()]
    dT = _E_den(Tflat, K0)
    pB = pair_E_sharp[0:11].list(); bsp = beta_star_pair.list()
    dB = _E_den(pB + bsp, K0)
    bp = beta_pair.list(); Mb = beta_tri.list()
    dC = _E_den(bp + Mb, K0)
    K = {'Q': np.array([[int(Q_gram[i, j]) for j in range(8)] for i in range(8)], dtype=np.int64),
         'pB': _E_real_arr(pB, K0, dB, (11,)), 'bsp': _E_real_arr(bsp, K0, dB, (8,)), 'dB': dB,
         'bp': _E_real_arr(bp, K0, dC, (8,)), 'Mb': _E_real_arr(Mb, K0, dC, (8, 8)), 'dC': dC,
         'T': _E_real_arr(Tflat, K0, dT, (8, 8, 8)), 'dT': dT}
    sides = []
    for Z in (X, Y):
        vz = [octonion_to_vector(Z[j], coxETFK, -1) for j in (3, 4, 5)]
        qs = [(v * Q_gram).list() for v in vz]
        Ms = [matrix_list_to_matrix(T_list, v).list() for v in vz]
        pE = [jordan_pairing_E(Z, TcoxK[j], -1) for j in range(27)]
        sides.append(_E_side_consts([Z[0], Z[1], Z[2]], pE, qs, Ms, K0))
    return K, sides[0], sides[1]

def G2_FC_dict_E_v1(a_split_dict, X, Y, n, m_list, chunk=100000, timing=False):
    m_list = [int(m) for m in m_list]
    L_m_list = len(m_list)
    coeff_dict = initialize_dict4(n, L_m_list)
    K0 = parent(X[0])
    pair_E_sharp_loc = vector([jordan_pairing(E_oct_sharp, TcoxK[j], -1) for j in range(27)])
    beta_vec = octonion_to_vector(beta_oct, coxETFK, -1)
    beta_star_vec = -octonion_to_vector(beta_oct_p_1, coxETFK, -1)
    K, SX, SY = _E_build_consts(X, Y, K0, pair_E_sharp_loc, beta_vec, beta_star_vec, Q_E8_gram, t3_cox_trilinear2)
    vcodes = np.array(sorted(_E_code(int(b), int(c), int(d)) for (b, c, d) in coeff_dict.keys()), dtype=np.int64)
    for k in _E_V1_TIMING: _E_V1_TIMING[k] = 0.0 if k != 'rows' else 0
    acc = {}
    rows = []
    t0 = _time.perf_counter()
    for key in a_split_dict.keys():
        vec_list = a_split_dict[key]
        h = [int(z) for z in vec_list[0]]
        for p in range(1, len(vec_list)):
            rows.append(h + [int(z) for z in vec_list[p]])
        if len(rows) >= chunk:
            Warr = np.array(rows, dtype=np.int64); rows = []
            _E_V1_TIMING['convert'] += _time.perf_counter() - t0
            _E_chunk(Warr, K, SX, SY, vcodes, acc, m_list)
            t0 = _time.perf_counter()
    if rows:
        Warr = np.array(rows, dtype=np.int64); rows = []
        _E_V1_TIMING['convert'] += _time.perf_counter() - t0
        _E_chunk(Warr, K, SX, SY, vcodes, acc, m_list)
    s = SX['d'] * SY['d']
    for key, S in acc.items():
        comps = []
        for m in m_list:
            re, im = S[m]
            den = QQ(s) ** m
            comps.append(K0([QQ(re) / den, QQ(im) / den]))
        coeff_dict[key] = coeff_dict[key] + vector(K0, comps)
    if timing:
        print("E_v1 timing (s): %s" % _E_V1_TIMING)
    return coeff_dict
