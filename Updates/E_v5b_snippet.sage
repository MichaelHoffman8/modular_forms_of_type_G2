# ======================================================================================
# G2_FC_dict_E_v5b  --  step K4: the v5 computation with checkpoints (resumable after a crash, sleep or Ctrl-C)
# Paste this block AFTER the E_v5 block.  No new .pyx file.
# Signature:  G2_FC_dict_E_v5b(X, Y, n, m_list, ckpt, nproc=None, depth=5, nbatch=60, timing=False, max_batches=None)
# The prefix pieces are split into nbatch interleaved batches (each batch is a representative sample of the whole, so all
# take about the same time).  After every batch the exact partial sums are written to the file `ckpt` (atomically).
# Calling the function again with the same arguments continues after the last finished batch.  The result is the same
# as G2_FC_dict_E_v5.  (max_batches is only for testing: stop after that many new batches and return None.)
# ======================================================================================
def _E_run_pieces(ctx, n, m_list, nproc, pieces, half):
    # runs the given prefix pieces; returns (acc, number_of_leaves, number_of_adds)
    if nproc == 1 or len(pieces) < 2 * nproc:
        f = _E_make_fused(ctx, n, m_list, half)
        for p in pieces:
            f.run_piece(p)
        nl, na = f.counts()
        return f.result(), nl, na
    import multiprocessing, traceback
    mp = multiprocessing.get_context("fork")
    tq = mp.Queue(); rq = mp.Queue()
    for p in pieces:
        tq.put(p)
    for _ in range(nproc):
        tq.put(None)
    def worker(k):
        try:
            f = _E_make_fused(ctx, n, m_list, half)
            while True:
                p = tq.get()
                if p is None:
                    break
                f.run_piece(p)
            nl, na = f.counts()
            rq.put((k, f.result(), nl, na, None))
        except BaseException:
            rq.put((k, None, 0, 0, traceback.format_exc()))
    procs = [mp.Process(target=worker, args=(k,)) for k in range(nproc)]
    acc = {}; nl_tot = 0; na_tot = 0; err = None
    try:
        for pr in procs:
            pr.start()
        for _ in range(nproc):
            k, a, nl, na, e = rq.get()
            if e is not None:
                err = e
            else:
                _E_merge(acc, a); nl_tot += nl; na_tot += na
        for pr in procs:
            pr.join()
    finally:
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
    if err is not None:
        raise RuntimeError("a worker process failed:\n" + err)
    return acc, nl_tot, na_tot

def _E_ckpt_read(ckpt, meta):
    import pickle
    if not _os.path.exists(ckpt):
        return None
    try:
        with open(ckpt, "rb") as fh:
            st = pickle.load(fh)
        if st.get("meta") != meta:
            raise ValueError("the checkpoint file %s belongs to a different run (%s, not %s)" % (ckpt, st.get("meta"), meta))
        return st
    except ValueError:
        raise
    except Exception as e:
        print("   (checkpoint %s unreadable: %r -- starting from scratch)" % (ckpt, e), flush=True)
        return None

def _E_ckpt_write(ckpt, st):
    import pickle
    tmp = ckpt + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(st, fh, protocol=4)
    _os.replace(tmp, ckpt)

def G2_FC_dict_E_v5b(X, Y, n, m_list, ckpt, nproc=None, depth=5, nbatch=60, timing=False, max_batches=None):
    m_list = [int(m) for m in m_list]
    n = int(n); depth = int(depth); nbatch = int(nbatch)
    if nproc is None:
        nproc = _os.cpu_count() or 1
    nproc = max(1, int(nproc))
    half = True
    meta = {"n": n, "m_list": m_list, "depth": depth, "nbatch": nbatch}
    ctx = _E_make_context(X, Y, n, m_list)
    pieces = _E_pieces(ctx, n, depth, half)
    batches = [pieces[i::nbatch] for i in range(nbatch)]
    st = _E_ckpt_read(ckpt, meta)
    if st is None:
        st = {"meta": meta, "done": [], "acc": {}, "leaves": 0, "adds": 0, "seconds": 0.0}
    else:
        print("   resuming from %s: %d of %d batches already done (%.0f s of earlier work)" % (ckpt, len(st["done"]), nbatch, st["seconds"]), flush=True)
    todo = [b for b in range(nbatch) if b not in st["done"]]
    new_done = 0
    t_start = _time.perf_counter()
    for b in todo:
        if max_batches is not None and new_done >= max_batches:
            return None
        t0 = _time.perf_counter()
        acc, nl, na = _E_run_pieces(ctx, n, m_list, nproc, batches[b], half)
        _E_merge(st["acc"], {k: {m: (int(re), int(im)) for m, (re, im) in S.items()} for k, S in acc.items()})
        st["done"].append(b); st["leaves"] += nl; st["adds"] += na
        dt = _time.perf_counter() - t0
        st["seconds"] += dt
        _E_ckpt_write(ckpt, st)
        new_done += 1
        left = nbatch - len(st["done"])
        if timing or True:
            print("   batch %d done (%d / %d), %.1f s; about %.0f s remaining" % (b, len(st["done"]), nbatch, dt, left * (_time.perf_counter() - t_start) / new_done), flush=True)
    coeff_dict = ctx['coeff_dict']
    _E_finalize(st["acc"], ctx['SX'], ctx['SY'], ctx['K0'], coeff_dict, m_list)
    if timing:
        print("E_v5b: %d processes, total work time %.1f s, vectors %d, key contributions %d" % (nproc, st["seconds"], 2 * st["leaves"] - 1, st["adds"]), flush=True)
    return coeff_dict
