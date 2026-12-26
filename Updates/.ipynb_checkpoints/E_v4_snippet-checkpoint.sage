# ======================================================================================
# G2_FC_dict_E_v4  --  step 4 (K1): compiled row kernel with exact 128-bit sums
# Paste this block AFTER the E_v3 block.   Needs  load("g2_enum.pyx")  and  load("g2_erows.pyx")  (class ERows).
# Signature:  G2_FC_dict_E_v4(X, Y, n, m_list, nproc=None, chunk=200000, depth=5, timing=False)
# What changed w.r.t. v3:
#   * the whole row arithmetic (B, C, D, val' and the sums of val'^m) is done by the C kernel ERows (g2_erows.pyx):
#     int32 arithmetic, 128-bit exact sums, no big temporary arrays, key lookup in a small table;
#   * the kernel stops with an OverflowError if |val'| >= 2^15 (then this n needs a wider kernel).
#   Requirements: all exponents in m_list between 1 and 7;  the scales dB = dC = dT = 1 (they are, for this X, Y).
# ======================================================================================
def _E_make_kernel(ctx, m_list):
    K = ctx['K']
    if K['dB'] != 1 or K['dC'] != 1 or K['dT'] != 1:
        raise ValueError("kernel needs dB = dC = dT = 1")
    keys = [(int(b), int(c), int(d)) for (b, c, d) in ctx['coeff_dict'].keys()]
    return ERows(K['Q'], K['pB'], K['bsp'], K['bp'], K['Mb'], K['T'], ctx['SX'], ctx['SY'], keys, m_list)

def _E_scan4(ctx, kern, prefix, chunk, n):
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
            kern.run(np.ascontiguousarray(W, dtype=np.int32))
    return nv, nr

def _E_run4(ctx, n, m_list, nproc, chunk, depth, verbose=True):
    n = int(n)
    if nproc == 1:
        kern = _E_make_kernel(ctx, m_list)
        nv, nr = _E_scan4(ctx, kern, None, chunk, n)
        return kern.result(), nv, nr
    import multiprocessing, traceback, time
    prefixes = G2Enum(ctx['Mr'], float(n) + 0.5).prefixes(depth)
    npre = len(prefixes)
    mp = multiprocessing.get_context("fork")
    tq = mp.Queue(); rq = mp.Queue()
    for p in prefixes:
        tq.put(p)
    for _ in range(nproc):
        tq.put(None)
    def worker(k):
        try:
            kern = _E_make_kernel(ctx, m_list)
            nv = 0; nr = 0; done = 0
            while True:
                p = tq.get()
                if p is None:
                    break
                a, b = _E_scan4(ctx, kern, p, chunk, n)
                nv += a; nr += b; done += 1
                if done % 20 == 0:
                    rq.put(('prog', k, 20))
            rq.put(('done', k, kern.result(), nv, nr, None))
        except BaseException:
            rq.put(('done', k, None, 0, 0, traceback.format_exc()))
    procs = [mp.Process(target=worker, args=(k,)) for k in range(nproc)]
    for pr in procs:
        pr.start()
    acc = {}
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

def G2_FC_dict_E_v4(X, Y, n, m_list, nproc=None, chunk=200000, depth=5, timing=False):
    m_list = [int(m) for m in m_list]
    n = int(n)
    if nproc is None:
        nproc = _os.cpu_count() or 1
    nproc = max(1, int(nproc))
    ctx = _E_make_context(X, Y, n, m_list)
    t0 = _time.perf_counter()
    acc, nv, nr = _E_run4(ctx, n, m_list, nproc, chunk, depth)
    t_run = _time.perf_counter() - t0
    coeff_dict = ctx['coeff_dict']
    _E_finalize(acc, ctx['SX'], ctx['SY'], ctx['K0'], coeff_dict, m_list)
    if timing:
        print("E_v4: %d processes, enumeration+kernel %.2f s; vectors %d, loop rows %d" % (nproc, t_run, nv, nr), flush=True)
    return coeff_dict
