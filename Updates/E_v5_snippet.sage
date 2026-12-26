# ======================================================================================
# G2_FC_dict_E_v5  --  steps K2 + K3: fused enumeration + row kernel, one vector of each pair {v,-v}
# Paste this block AFTER the E_v4 block.   Needs  load("g2_enum.pyx")  and  load("g2_efused.pyx")  (class EFused).
# Signature:  G2_FC_dict_E_v5(X, Y, n, m_list, nproc=None, depth=5, half=True, timing=False)
# What changed w.r.t. v4:
#   * the enumeration, the mapping to the original coordinates, the key (B,C,D), val' and the exact 128-bit sums are one
#     C loop (g2_efused.pyx): no 200000-row arrays, no numpy matrix products, no Python in the inner loop;
#   * half=True: only one vector of every pair {v,-v} is enumerated.  Using B(-v) = -B(v), C(-v) = C(v), D(-v) = -D(v),
#     val'(-v) = -val'(v):  B=1: key (1,C,D), +val';  B=-1: key (1,C,-D), -val';  B=0: keys (0,C,D) with +val' and (0,C,-D) with -val'.
#     half=False enumerates every vector (for checking).
# ======================================================================================
def _E_make_fused(ctx, n, m_list, half):
    K = ctx['K']
    if K['dB'] != 1 or K['dC'] != 1 or K['dT'] != 1:
        raise ValueError("kernel needs dB = dC = dT = 1")
    keys = [(int(b), int(c), int(d)) for (b, c, d) in ctx['coeff_dict'].keys()]
    Tmap = np.rint(ctx['Tf']).astype(np.int64)
    return EFused(ctx['Mr'], Tmap, float(n) + 0.5, K['Q'], K['pB'], K['bsp'], K['bp'], K['Mb'], K['T'],
                  ctx['SX'], ctx['SY'], keys, m_list, bool(half))

def _E_pieces(ctx, n, depth, half):
    pre = G2Enum(ctx['Mr'], float(n) + 0.5).prefixes(depth)
    if half:
        keep = []
        for p in pre:
            nz = [z for z in p if z != 0]
            if not nz or nz[0] > 0:
                keep.append(p)
        pre = keep
    return pre

def _E_run5(ctx, n, m_list, nproc, depth, half, verbose=True):
    n = int(n)
    pieces = _E_pieces(ctx, n, depth, half)
    npre = len(pieces)
    def vectors(leaves):
        return 2 * leaves - 1 if half else leaves
    if nproc == 1:
        f = _E_make_fused(ctx, n, m_list, half)
        for p in pieces:
            f.run_piece(p)
        nl, na = f.counts()
        return f.result(), vectors(nl), na
    import multiprocessing, traceback, time
    mp = multiprocessing.get_context("fork")
    tq = mp.Queue(); rq = mp.Queue()
    for p in pieces:
        tq.put(p)
    for _ in range(nproc):
        tq.put(None)
    def worker(k):
        try:
            f = _E_make_fused(ctx, n, m_list, half)
            done = 0
            while True:
                p = tq.get()
                if p is None:
                    break
                f.run_piece(p); done += 1
                if done % 20 == 0:
                    rq.put(('prog', k, 20))
            nl, na = f.counts()
            rq.put(('done', k, f.result(), nl, na, None))
        except BaseException:
            rq.put(('done', k, None, 0, 0, traceback.format_exc()))
    procs = [mp.Process(target=worker, args=(k,)) for k in range(nproc)]
    for pr in procs:
        pr.start()
    acc = {}
    t0 = time.perf_counter(); tasks_done = 0; finished = 0; nl_tot = 0; na_tot = 0; err = None; last = 0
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
                _E_merge(acc, acc_w); nl_tot += a; na_tot += b
    for pr in procs:
        pr.join()
    if err is not None:
        raise RuntimeError("a worker process failed:\n" + err)
    return acc, vectors(nl_tot), na_tot

def G2_FC_dict_E_v5(X, Y, n, m_list, nproc=None, depth=5, half=True, timing=False):
    m_list = [int(m) for m in m_list]
    n = int(n)
    if nproc is None:
        nproc = _os.cpu_count() or 1
    nproc = max(1, int(nproc))
    ctx = _E_make_context(X, Y, n, m_list)
    t0 = _time.perf_counter()
    acc, nv, na = _E_run5(ctx, n, m_list, nproc, depth, half)
    t_run = _time.perf_counter() - t0
    coeff_dict = ctx['coeff_dict']
    _E_finalize(acc, ctx['SX'], ctx['SY'], ctx['K0'], coeff_dict, m_list)
    if timing:
        print("E_v5: %d processes, half=%s, enumeration+kernel %.2f s; vectors %d, key contributions %d" % (nproc, half, t_run, nv, na), flush=True)
    return coeff_dict
