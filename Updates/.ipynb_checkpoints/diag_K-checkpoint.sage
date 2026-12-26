# diag_K.sage -- measurements to plan the Cython kernel for large n.   Changes nothing.
# Needs the same files as test_E_v3.sage (E_v1, E_v2, E_v3 blocks pasted in g2_motives_copy.sage; g2_enum.pyx).
# Run:   caffeinate -dims sage diag_K.sage      (about 2-3 minutes)
import time, os, json, random, datetime
N = int(8)                    # shell size used for the sample
NPIECES = int(40)             # random pieces of the enumeration tree that are sampled
STAT_ROWS = int(40000)        # rows per piece used for the size statistics
M_LIST = [1, 3, 5, 7]
OUT = "reference_E"
os.makedirs(OUT, exist_ok=True)
def log(msg):
    line = "%s  %s" % (datetime.datetime.now().strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    open(os.path.join(OUT, "diag_K.log"), "a").write(line + "\n")
load("g2_enum.pyx")
load("g2_motives_copy.sage")
X1_E, Y1_E = list_to_oct_pair_E([1, 1, -1], [], [-2, 1], Xoct, Yoct)
ctx = _E_make_context(X1_E, Y1_E, N, M_LIST)
K = ctx['K']; SX = ctx['SX']; SY = ctx['SY']
log("scales: dX=%d dY=%d  dB=%d dC=%d dT=%d" % (SX['d'], SY['d'], K['dB'], K['dC'], K['dT']))
def dens(a):
    a = np.asarray(a); return "%d/%d nonzero, max |entry| %d" % (np.count_nonzero(a), a.size, int(np.abs(a).max()) if a.size else 0)
log("T (8x8x8 trilinear): %s" % dens(K['T']))
log("Mb (beta trilinear): %s" % dens(K['Mb']))
for name, S in (("X", SX), ("Y", SY)):
    log("%s: s %s | p %s" % (name, dens(np.stack(S['s'])), dens(np.stack(S['p']))))
    for i in range(3):
        log("   %s: q%d %s | M%d re %s | M%d im %s" % (name, i + 1, dens(np.stack(S['q'][i])), i + 1, dens(S['M'][i][0]), i + 1, dens(S['M'][i][1])))
# ---- sample pieces of the enumeration tree
prefixes = G2Enum(ctx['Mr'], float(N) + 0.5).prefixes(5)
rnd = random.Random(int(1))
chosen = rnd.sample(range(len(prefixes)), NPIECES)
tot = {'enum': 0.0, 'map': 0.0, 'vec': 0, 'rows': 0}
for k in _E_V1_TIMING: _E_V1_TIMING[k] = 0.0 if k != 'rows' else 0
vmax = []; stats = {'XE': 0, 'XT': 0, 'YE': 0, 'YT': 0}
for pi in chosen:
    enum = G2Enum(ctx['Mr'], float(N) + 0.5, prefixes[pi])
    buf = np.empty((200000, 27), dtype=np.int32)
    first = True
    while True:
        t0 = time.perf_counter(); k = enum.fill(buf); tot['enum'] += time.perf_counter() - t0
        if k == 0: break
        t0 = time.perf_counter()
        Xf = np.rint(buf[:k].astype(np.float64) @ ctx['Tf'])
        q = np.rint(((Xf @ ctx['Mf']) * Xf).sum(axis=1) / 2.0)
        Xi = Xf.astype(np.int64)
        good = (q <= N)
        Bf = Xi @ ctx['pf']
        sel = good & (Bf > -ctx['dBf']) & (Bf < 2 * ctx['dBf'])
        W = Xi[sel]
        tot['map'] += time.perf_counter() - t0
        tot['vec'] += int(good.sum()); tot['rows'] += int(sel.sum())
        if W.shape[0] > 0:
            _E_chunk(W, ctx['K'], ctx['SX'], ctx['SY'], ctx['vcodes'], {}, M_LIST)
            if first:
                first = False
                Ws = W[:STAT_ROWS]
                c1, c2, c3 = Ws[:, 0], Ws[:, 1], Ws[:, 2]; x1, v2, v3 = Ws[:, 3:11], Ws[:, 11:19], Ws[:, 19:27]
                hq = lambda a: (((a @ K['Q']) * a).sum(axis=1)) // 2
                a1, a2, a3 = hq(x1), hq(v2), hq(v3)
                XEr, XEi, XTr, XTi = _E_side_vals(Ws, c1, c2, c3, x1, v2, v3, a1, a2, a3, SX)
                YEr, YEi, YTr, YTi = _E_side_vals(Ws, c1, c2, c3, x1, v2, v3, a1, a2, a3, SY)
                vre = XEr * YTr - XEi * YTi - (YEr * XTr - YEi * XTi)
                vim = XEr * YTi + XEi * YTr - (YEr * XTi + YEi * XTr)
                vmax.append(np.maximum(np.abs(vre), np.abs(vim)).astype(np.float64))
                stats['XE'] = max(stats['XE'], int(max(np.abs(XEr).max(), np.abs(XEi).max())))
                stats['XT'] = max(stats['XT'], int(max(np.abs(XTr).max(), np.abs(XTi).max())))
                stats['YE'] = max(stats['YE'], int(max(np.abs(YEr).max(), np.abs(YEi).max())))
                stats['YT'] = max(stats['YT'], int(max(np.abs(YTr).max(), np.abs(YTi).max())))
v = np.concatenate(vmax)
log("---- sample: %d pieces of %d, %d vectors, %d loop rows (%.0f%%) ----" % (NPIECES, len(prefixes), tot['vec'], tot['rows'], 100.0 * tot['rows'] / max(tot['vec'], 1)))
log("time split (single process, seconds):  enumeration %.2f | map+filter %.2f | arithmetic %.2f | exact power sums %.2f" % (
    tot['enum'], tot['map'], _E_V1_TIMING['arith'], _E_V1_TIMING['powers']))
log("per vector: enumeration %.3f us, map+filter %.3f us;   per loop row: arithmetic %.3f us, power sums %.3f us" % (
    1e6 * tot['enum'] / tot['vec'], 1e6 * tot['map'] / tot['vec'], 1e6 * _E_V1_TIMING['arith'] / tot['rows'], 1e6 * _E_V1_TIMING['powers'] / tot['rows']))
log("sizes of the integers (n=%d sample, %d rows):  max |XE'| %d, |XT'| %d, |YE'| %d, |YT'| %d" % (N, len(v), stats['XE'], stats['XT'], stats['YE'], stats['YT']))
log("|val'| (max of re,im):  median %.0f, 99.99%% %.0f, max %.0f  (log2 max = %.1f; val'^7 then has about %.0f bits)" % (
    np.median(v), np.percentile(v, 99.99), v.max(), np.log2(max(v.max(), 1)), 7 * np.log2(max(v.max(), 1))))
# ---- symmetry check on the saved n=8 / n=9 result: coefficient of (0,c,-d) = (-1)^m * coefficient of (0,c,d)
for nn in (8, 9):
    f = os.path.join(OUT, "E_v3_n%d.json" % nn)
    if not os.path.exists(f): continue
    vals = json.load(open(f))["values"]
    K0 = parent(X1_E[0]); t = K0.gen()
    ev = lambda s: sage_eval(s, locals={'t': t})
    bad = 0; checked = 0
    for key, comp in vals.items():
        b, c, d = [int(z) for z in key.strip("()").split(",")]
        if b == 0 and d > 0 and str((0, c, -d)) in vals:
            comp2 = vals[str((0, c, -d))]
            checked += 1
            for m, s1, s2 in zip(M_LIST, comp, comp2):
                if ev(s2) != (-1) ** m * ev(s1): bad += 1
    log("n=%d: symmetry (0,c,-d) <-> (0,c,d) checked on %d key pairs: %d violations" % (nn, checked, bad))
