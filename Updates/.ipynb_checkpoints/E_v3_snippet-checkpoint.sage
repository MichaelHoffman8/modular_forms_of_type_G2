# ======================================================================================
# G2_FC_dict_E_v3  --  step 3: several processes
# Paste this block AFTER the E_v2 block.   Needs the NEW g2_enum.pyx (it now has G2Enum(Mr, T, prefix) and .prefixes(k)).
# Signature:  G2_FC_dict_E_v3(X, Y, n, m_list, nproc=None, chunk=200000, depth=5, timing=False)
# What changed w.r.t. v2:
#   * the enumeration tree is cut into pieces by fixing the top `depth` coordinates (a few thousand pieces);
#     nproc worker processes (fork) take pieces from a shared queue, so a process that finishes early takes the next piece;
#   * every worker accumulates its own exact power sums; the parent adds them up and builds the result.
# ======================================================================================
import os as _os

def _E_make_context(X, Y, n, m_list):
    n = int(n)
    coeff_dict = initialize_dict4(n, len(m_list))
    K0 = parent(X[0])
    pair_E_sharp_loc = vector([jordan_pairing(E_oct_sharp, TcoxK[j], -1) for j in range(27)])
    beta_vec = octonion_to_vector(beta_oct, coxETFK, -1)
    beta_star_vec = -octonion_to_vector(beta_oct_p_1, coxETFK, -1)
    K, SX, SY = _E_build_consts(X, Y, K0, pair_E_sharp_loc, beta_vec, beta_star_vec, Q_E8_gram, t3_cox_trilinear2)
    vcodes = np.array(sorted(_E_code(int(b), int(c), int(d)) for (b, c, d) in coeff_dict.keys()), dtype=np.int64)
    pfull = pair_E_sharp_loc.list()
    dBf = _E_den(pfull, K0)
    pf = _E_real_arr(pfull, K0, dBf, (27,))
    Msage = matrix(ZZ, J_E_gram_mat2)
    Uc = Msage.LLL_gram()
    Mnp = np.array([[int(Msage[i, j]) for j in range(27)] for i in range(27)], dtype=np.int64)
    Unp = np.array([[int(Uc[i, j]) for j in range(27)] for i in range(27)], dtype=np.int64)
    if abs(int(round(np.linalg.det(Unp.astype(np.float64))))) != 1:
        raise ValueError("LLL transformation is not unimodular")
    cands = [(Unp.T @ Mnp @ Unp, Unp.T), (Unp @ Mnp @ Unp.T, Unp)]
    Mr, Tmap = min(cands, key=lambda c: int(np.trace(c[0])))
    return {'coeff_dict': coeff_dict, 'K0': K0, 'K': K, 'SX': SX, 'SY': SY, 'vcodes': vcodes, 'pf': pf, 'dBf': dBf,
            'Mr': Mr, 'Tf': Tmap.astype(np.float64), 'Mf': Mnp.astype(np.float64)}

def _E_scan(ctx, prefix, chunk, acc, n, m_list):
    """enumerate the subtree below `prefix` (None = everything); add the power sums to acc; return (vectors, rows)"""
    enum = G2Enum(ctx['Mr'], float(n) + 0.5) if prefix is None else G2Enum(ctx['Mr'], float(n) + 0.5, prefix)
    buf = np.empty((chunk, 27), dtype=np.int32)
    nv = 0; nr = 0
    while True:
        k = enum.fill(buf)
        if k == 0:
            break
        Xf = np.rint(buf[:k].astype(np.float64) @ ctx['Tf'])
        q = np.rint(((Xf @ ctx['Mf']) * Xf).sum(axis=1) / 2.0)
        Xi = Xf.astype(np.int64)
        good = (q <= n)
        Bf = Xi @ ctx['pf']
        sel = good & (Bf > -ctx['dBf']) & (Bf < 2 * ctx['dBf'])
        nv += int(good.sum()); nr += int(sel.sum())
        W = Xi[sel]
        if W.shape[0] > 0:
            _E_chunk(W, ctx['K'], ctx['SX'], ctx['SY'], ctx['vcodes'], acc, m_list)
    return nv, nr

def _E_merge(acc, other):
    for key, S in other.items():
        tgt = acc.setdefault(key, {})
        for m, (re, im) in S.items():
            e = tgt.setdefault(m, [0, 0]); e[0] += re; e[1] += im

def _E_run(ctx, n, m_list, nproc, chunk, depth, verbose=True):
    n = int(n)
    acc = {}
    if nproc == 1:
        nv, nr = _E_scan(ctx, None, chunk, acc, n, m_list)
        return acc, nv, nr
    import multiprocessing, traceback, time
    prefixes = G2Enum(ctx['Mr'], float(n) + 0.5).prefixes(depth)
    npre = len(prefixes)
    mp = multiprocessing.get_context("fork")          # children inherit ctx; nothing big is pickled
    tq = mp.Queue(); rq = mp.Queue()
    for p in prefixes:
        tq.put(p)
    for _ in range(nproc):
        tq.put(None)
    def worker(k):
        try:
            acc_w = {}; nv = 0; nr = 0; done = 0
            while True:
                p = tq.get()
                if p is None:
                    break
                a, b = _E_scan(ctx, p, chunk, acc_w, n, m_list)
                nv += a; nr += b; done += 1
                if done % 20 == 0:
                    rq.put(('prog', k, 20))
            rq.put(('done', k, acc_w, nv, nr, None))
        except BaseException:
            rq.put(('done', k, None, 0, 0, traceback.format_exc()))
    procs = [mp.Process(target=worker, args=(k,)) for k in range(nproc)]
    for pr in procs:
        pr.start()
    t0 = time.perf_counter(); tasks_done = 0; finished = 0; nv = 0; nr = 0; err = None; last = 0
    while finished < nproc:
        msg = rq.get()
        if msg[0] == 'prog':
            tasks_done += msg[2]
            if verbose and tasks_done - last >= max(20, npre // 20):
                last = tasks_done
                print("   ... %d / %d pieces done, %.0f s elapsed" % (tasks_done, npre, time.perf_counter() - t0), flush=True)
        else:
            finished += 1
            _, k, acc_w, a, b, e = msg
            if e is not None:
                err = e
            else:
                _E_merge(acc, acc_w); nv += a; nr += b
    for pr in procs:
        pr.join()
    if err is not None:
        raise RuntimeError("a worker process failed:\n" + err)
    return acc, nv, nr

def G2_FC_dict_E_v3(X, Y, n, m_list, nproc=None, chunk=200000, depth=5, timing=False):
    m_list = [int(m) for m in m_list]
    n = int(n)
    if nproc is None:
        nproc = _os.cpu_count() or 1
    nproc = max(1, int(nproc))
    ctx = _E_make_context(X, Y, n, m_list)
    t0 = _time.perf_counter()
    acc, nv, nr = _E_run(ctx, n, m_list, nproc, chunk, depth)
    t_run = _time.perf_counter() - t0
    coeff_dict = ctx['coeff_dict']
    _E_finalize(acc, ctx['SX'], ctx['SY'], ctx['K0'], coeff_dict, m_list)
    if timing:
        print("E_v3: %d processes, enumeration+arithmetic %.2f s; vectors %d, loop rows %d" % (nproc, t_run, nv, nr), flush=True)
    return coeff_dict
