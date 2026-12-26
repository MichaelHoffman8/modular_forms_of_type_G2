# ======================================================================================
# G2_FC_dict_E_v2  --  step 2: no short-vector list, no splitting dictionary, no Sage vectors
# Paste this block AFTER the E_v1 block at the end of g2_motives_copy.sage.   Needs  load("g2_enum.pyx")  (class G2Enum).
# Signature:  G2_FC_dict_E_v2(X, Y, n, m_list)     (no a_split_dict any more)
# What changed w.r.t. v1:
#   * the lattice J_E_2 is LLL-reduced and all vectors with Q(v) <= n are enumerated in blocks by the compiled
#     Fincke-Pohst enumerator G2Enum (g2_enum.pyx); every block is mapped back to the original coordinates,
#     the exact norm Q(v) is rechecked, and the filter  -1 < pair_E_sharp.v < 2  is applied with integer arithmetic;
#   * the surviving rows go straight into the v1 block arithmetic.  Nothing but one block (~200000 rows) is in memory.
# ======================================================================================
_E_V2_TIMING = {'enum': 0.0, 'map': 0.0, 'vectors': 0, 'rows': 0}

def _E_finalize(acc, SX, SY, K0, coeff_dict, m_list):
    s = SX['d'] * SY['d']
    for key, S in acc.items():
        comps = []
        for m in m_list:
            re, im = S[m]
            den = QQ(s) ** m
            comps.append(K0([QQ(re) / den, QQ(im) / den]))
        coeff_dict[key] = coeff_dict[key] + vector(K0, comps)

def G2_FC_dict_E_v2(X, Y, n, m_list, chunk=200000, timing=False):
    m_list = [int(m) for m in m_list]
    n = int(n)
    L_m_list = len(m_list)
    coeff_dict = initialize_dict4(n, L_m_list)
    K0 = parent(X[0])
    pair_E_sharp_loc = vector([jordan_pairing(E_oct_sharp, TcoxK[j], -1) for j in range(27)])
    beta_vec = octonion_to_vector(beta_oct, coxETFK, -1)
    beta_star_vec = -octonion_to_vector(beta_oct_p_1, coxETFK, -1)
    K, SX, SY = _E_build_consts(X, Y, K0, pair_E_sharp_loc, beta_vec, beta_star_vec, Q_E8_gram, t3_cox_trilinear2)
    vcodes = np.array(sorted(_E_code(int(b), int(c), int(d)) for (b, c, d) in coeff_dict.keys()), dtype=np.int64)
    pfull = pair_E_sharp_loc.list()
    dBf = _E_den(pfull, K0)
    pf = _E_real_arr(pfull, K0, dBf, (27,))
    # ---- LLL-reduced form of the lattice
    Msage = matrix(ZZ, J_E_gram_mat2)
    Uc = Msage.LLL_gram()
    Mnp = np.array([[int(Msage[i, j]) for j in range(27)] for i in range(27)], dtype=np.int64)
    Unp = np.array([[int(Uc[i, j]) for j in range(27)] for i in range(27)], dtype=np.int64)
    if abs(int(round(np.linalg.det(Unp.astype(np.float64))))) != 1:
        raise ValueError("LLL transformation is not unimodular")
    cands = [(Unp.T @ Mnp @ Unp, Unp.T), (Unp @ Mnp @ Unp.T, Unp)]   # (reduced Gram matrix, map y -> x for row vectors)
    Mr, Tmap = min(cands, key=lambda c: int(np.trace(c[0])))
    Tf = Tmap.astype(np.float64); Mf = Mnp.astype(np.float64)
    for k in _E_V1_TIMING: _E_V1_TIMING[k] = 0.0 if k != 'rows' else 0
    for k in _E_V2_TIMING: _E_V2_TIMING[k] = 0.0 if k not in ('vectors', 'rows') else 0
    enum = G2Enum(Mr, float(n) + 0.5)
    buf = np.empty((chunk, 27), dtype=np.int32)
    acc = {}
    while True:
        t0 = _time.perf_counter()
        k = enum.fill(buf)
        _E_V2_TIMING['enum'] += _time.perf_counter() - t0
        if k == 0:
            break
        t0 = _time.perf_counter()
        Xf = np.rint(buf[:k].astype(np.float64) @ Tf)
        q = np.rint(((Xf @ Mf) * Xf).sum(axis=1) / 2.0)
        Xi = Xf.astype(np.int64)
        good = (q <= n)
        Bf = Xi @ pf
        sel = good & (Bf > -dBf) & (Bf < 2 * dBf)
        _E_V2_TIMING['vectors'] += int(good.sum())
        _E_V2_TIMING['rows'] += int(sel.sum())
        W = Xi[sel]
        _E_V2_TIMING['map'] += _time.perf_counter() - t0
        if W.shape[0] > 0:
            _E_chunk(W, K, SX, SY, vcodes, acc, m_list)
    _E_finalize(acc, SX, SY, K0, coeff_dict, m_list)
    if timing:
        print("E_v2 timing (s): enumerate %.2f, map+filter %.2f, arithmetic %.2f, powers %.2f;  vectors %d, loop rows %d" % (
            _E_V2_TIMING['enum'], _E_V2_TIMING['map'], _E_V1_TIMING['arith'], _E_V1_TIMING['powers'],
            _E_V2_TIMING['vectors'], _E_V2_TIMING['rows']))
    return coeff_dict
