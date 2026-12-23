import os, sys, time, csv, json, traceback

load("g2_kernel.pyx")
load("copy_6.sage")
X1, Y1 = list_to_oct_pair_vec([], [], [], Xoct, Yoct)

m_list = [2]  # change here if you want the author's [0, 1, 2]
NPROC = 10
ns = [int(a) for a in sys.argv[1:] if a.isdigit()] or [int(z) for z in [8, 9, 10, 11, 12, 13, 14]]

os.makedirs("reference", exist_ok=True)
LOG = "reference/v6_large_log.txt"
TIMINGS = "reference/v6_timings.csv"

def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S  ") + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

def parts(c):
    a, b = K(c).list()
    return str(QQ(a)), str(QQ(b))

def fmt(c):
    a, b = [QQ(z) for z in K(c).list()]
    if b == 0:
        return str(a)
    return "%s%s%si" % (a, "+" if b > 0 else "-", abs(b))

def find_earlier(n):
    """an earlier saved result for this n (from v5 / v6 / the original), if any, to cross-check against"""
    for name in ["reference/orig_n%d.sobj" % n, "reference/ref_n%d.sobj" % n,
                 "reference/v5ref_n%d.sobj" % n, "reference/v6ref_n%d.sobj" % n]:
        if os.path.exists(name):
            return name
    return None

def write_results(n, r, t_v6, earlier_name, earlier):
    n = int(n)
    keys = sorted(r.keys(), key=lambda k: tuple(int(z) for z in k))
    rows = []
    for k in keys:
        kk = tuple(int(z) for z in k)
        for j, m in enumerate(m_list):
            c6 = r[k][j]
            ce = earlier[k][j] if (earlier is not None and k in earlier) else None
            rows.append({
                "n": n, "b": kk[0], "c": kk[1], "d": kk[2], "m": int(m),
                "v6": fmt(c6), "v6_re": parts(c6)[0], "v6_im": parts(c6)[1],
                "earlier": fmt(ce) if ce is not None else "",
                "match": (ce == c6) if ce is not None else None,
            })
    all_match = None if earlier is None else all(r_["match"] for r_ in rows)
    base = "reference/v6_results_n%d" % n
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "b", "c", "d", "m", "v6", "v6_re", "v6_im", "earlier", "match"])
        w.writeheader()
        w.writerows(rows)
    with open(base + ".json", "w") as f:
        json.dump({"n": n, "m_list": [int(m) for m in m_list], "time_v6_s": float(t_v6),
                   "nproc": int(NPROC), "num_keys": int(len(r)),
                   "compared_with": earlier_name, "all_match": all_match, "rows": rows}, f, indent=1)
    with open(base + ".txt", "w") as f:
        f.write("n = %d    m_list = %s    nproc = %d\n" % (n, [int(m) for m in m_list], int(NPROC)))
        f.write("v6 time: %.2f s    keys: %d    compared with: %s    all match: %s\n\n" %
                (float(t_v6), len(r), earlier_name, all_match))
        wv = int(max([len(x["v6"]) for x in rows] + [8]))
        f.write("%-14s %3s  %-*s  %s\n" % ("key (b,c,d)", "m", wv, "v6", "match earlier"))
        f.write("-" * (14 + 3 + wv + 18) + "\n")
        last = None
        for x in rows:
            kstr = "(%d,%d,%d)" % (x["b"], x["c"], x["d"])
            mt = "-" if x["match"] is None else ("ok" if x["match"] else "DIFFERENT")
            f.write("%-14s %3d  %-*s  %s\n" % (kstr if kstr != last else "", x["m"], wv, x["v6"], mt))
            last = kstr
    return all_match

log("==== start: n = %s, m_list = %s, nproc = %d ====" % (ns, m_list, NPROC))
if not os.path.exists(TIMINGS):
    with open(TIMINGS, "w") as f:
        f.write("n,keys,seconds,status\n")

for n in [int(z) for z in ns]:
    fn = "reference/v6_n%d.sobj" % n
    meta = "reference/v6_n%d_time.txt" % n
    try:
        if os.path.exists(fn) and os.path.exists(meta):
            r = load(fn)
            t_v6 = float(open(meta).read())
            log("n=%d  loaded saved v6 result (%s), %.1f s when computed" % (n, fn, t_v6))
        else:
            log("n=%d  starting v6 ..." % n)
            t = walltime()
            r = G2_FC_dict_I_v6(n, m_list, X1, Y1, nproc=NPROC)
            t_v6 = float(walltime(t))
            save(r, "reference/v6_n%d" % n)
            with open(meta, "w") as f:
                f.write(str(t_v6))
            log("n=%d  v6 finished: %.1f s (%.2f min), %d keys" % (n, t_v6, t_v6 / 60.0, len(r)))
        earlier_name = find_earlier(n)
        earlier = load(earlier_name) if earlier_name else None
        all_match = write_results(n, r, t_v6, earlier_name, earlier)
        if earlier_name is None:
            log("n=%d  no earlier result to compare with; tables written to reference/v6_results_n%d.*" % (n, n))
        else:
            log("n=%d  matches %s : %s   (tables in reference/v6_results_n%d.csv/.json/.txt)" % (n, earlier_name, all_match, n))
        with open(TIMINGS, "a") as f:
            f.write("%d,%d,%.2f,ok\n" % (n, len(r), t_v6))
    except BaseException:
        err = traceback.format_exc()
        log("n=%d  FAILED:\n%s" % (n, err))
        with open(TIMINGS, "a") as f:
            f.write("%d,,,failed\n" % n)
        if isinstance(sys.exc_info()[1], KeyboardInterrupt):
            break

log("==== done ====")