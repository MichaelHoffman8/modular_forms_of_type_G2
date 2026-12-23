# run_all_m2.sage
# ---------------------------------------------------------------------------
# Recompute everything for m_list = [2], with BOTH the original G2_FC_dict_I and the
# final G2_FC_dict_I_v6, and log every single computation (timing, keys, values).
#
# Run from the folder that contains copy_6.sage and g2_kernel.pyx:
#       caffeinate -dims sage run_all_m2.sage
# (keep the Mac plugged in; the whole script takes a few hours, see the settings.)
#
# Everything is written to the folder  results_m2/ :
#   timings_m2.csv            one line per computation (function, n, nproc, run, keys, seconds, status)
#   v6_timings.csv            n,keys,seconds,status   (v6, 10 processes, first run; for the report chart)
#   times_orig.csv            n,seconds               (original; for the report chart)
#   orig_n<n>.json            the dictionary computed by the original function
#   v6_n<n>.json              the dictionary computed by v6 (first run with NPROC processes)
#   results_n<n>.json/.csv/.txt   rows b,c,d,m,orig,v6,match  (the format make_tables.py reads)
#   SUMMARY.txt               timing table + all checks
#   run_all_m2.log            the log
# The script can be stopped and started again: finished (function, n) pairs are skipped
# (set RESUME = False to recompute everything from scratch).
# ---------------------------------------------------------------------------
import os, sys, json, time, csv, datetime, traceback

# ============================ settings =====================================
M_LIST      = [2]
NPROC       = 10                    # processes for v6
V6_N        = list(range(3, 15))    # v6 for n = 3,...,14
ORIG_N      = list(range(3, 8))     # original for n = 3,...,7  (n=7 takes the longest; n=8 would take hours,
                                    #  use  list(range(3, 9))  only if you want to leave it running ~6 h)
V6_REPEAT_MAXN = 10                 # for n <= this, v6 is timed 3 times (the first run is the one saved)
V6_REPEATS     = 3
V6_SERIAL_MAXN = 9                  # additionally time v6 with nproc=1 for n <= this
OUT         = "results_m2"
RESUME      = True
# ===========================================================================

os.makedirs(OUT, exist_ok=True)
LOGFILE = os.path.join(OUT, "run_all_m2.log")

def log(msg):
    line = "%s  %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOGFILE, "a") as f:
        f.write(line + "\n")

# ---------------------------------------------------------------- load code
print("Compiling g2_kernel.pyx...", flush=True)
load("g2_kernel.pyx")
load("copy_6.sage")
X1, Y1 = list_to_oct_pair_vec([], [], [], Xoct, Yoct)
M_LIST = [int(m) for m in M_LIST]

# ---------------------------------------------------------------- helpers
TIMINGS = os.path.join(OUT, "timings_m2.csv")
if not os.path.exists(TIMINGS):
    with open(TIMINGS, "w") as f:
        f.write("timestamp,function,n,nproc,run,keys,seconds,status\n")

def log_timing(fn, n, nproc, run, keys, seconds, status):
    with open(TIMINGS, "a") as f:
        f.write("%s,%s,%d,%d,%d,%d,%.4f,%s\n" % (
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), fn, int(n), int(nproc), int(run),
            int(keys), float(seconds), status))
    refresh_chart_files()

def read_timings():
    rows = []
    with open(TIMINGS) as f:
        for r in csv.DictReader(f):
            r["n"] = int(r["n"]); r["nproc"] = int(r["nproc"]); r["run"] = int(r["run"])
            r["keys"] = int(r["keys"]); r["seconds"] = float(r["seconds"])
            rows.append(r)
    return rows

def refresh_chart_files():
    rows = read_timings()
    v6 = sorted([r for r in rows if r["function"] == "v6" and r["nproc"] == int(NPROC) and r["run"] == 1],
                key=lambda r: r["n"])
    with open(os.path.join(OUT, "v6_timings.csv"), "w") as f:
        f.write("n,keys,seconds,status\n")
        for r in v6:
            f.write("%d,%d,%.4g,%s\n" % (r["n"], r["keys"], r["seconds"], r["status"]))
    og = sorted([r for r in rows if r["function"] == "original" and r["status"] == "ok"],
                key=lambda r: r["n"])
    with open(os.path.join(OUT, "times_orig.csv"), "w") as f:
        f.write("n,seconds\n")
        for r in og:
            f.write("%d,%.4g\n" % (r["n"], r["seconds"]))

def dict_to_rows(d):
    """{(b,c,d): vector}  ->  {(b,c,d,m): 'string of the coefficient'}"""
    out = {}
    for k, v in d.items():
        b, c, dd = [int(z) for z in k]
        vals = [str(z) for z in v]
        for j in range(len(M_LIST)):
            out[(b, c, dd, M_LIST[j])] = vals[j]
    return out

def save_result(kind, n, nproc, seconds, rows):
    js = {"kind": kind, "n": int(n), "m_list": M_LIST, "nproc": int(nproc), "seconds": float(seconds),
          "rows": [{"b": k[0], "c": k[1], "d": k[2], "m": k[3], "value": rows[k]} for k in sorted(rows)]}
    with open(os.path.join(OUT, "%s_n%d.json" % (kind, int(n))), "w") as f:
        json.dump(js, f, indent=1)

def load_result(kind, n):
    p = os.path.join(OUT, "%s_n%d.json" % (kind, int(n)))
    if not os.path.exists(p):
        return None
    js = json.load(open(p))
    return {(r["b"], r["c"], r["d"], r["m"]): r["value"] for r in js["rows"]}, js

def write_combined(n):
    """results_n<n>.json/.csv/.txt from whatever of orig_n<n>/v6_n<n> exists."""
    n = int(n)
    o = load_result("orig", n)
    v = load_result("v6", n)
    orows = o[0] if o else {}
    vrows = v[0] if v else {}
    keys = sorted(set(orows) | set(vrows), key=lambda k: (k[0]**2 - 2*k[1], k[0], k[1], k[2], k[3]))
    rows = []
    for k in keys:
        ov = orows.get(k); vv = vrows.get(k)
        match = (ov == vv) if (ov is not None and vv is not None) else None
        rows.append({"n": n, "b": k[0], "c": k[1], "d": k[2], "m": k[3], "orig": ov, "v6": vv, "match": match})
    js = {"n": n, "m_list": M_LIST,
          "orig_seconds": (o[1]["seconds"] if o else None), "v6_seconds": (v[1]["seconds"] if v else None),
          "rows": rows}
    with open(os.path.join(OUT, "results_n%d.json" % n), "w") as f:
        json.dump(js, f, indent=1)
    with open(os.path.join(OUT, "results_n%d.csv" % n), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "b", "c", "d", "m", "orig", "v6", "match"])
        for r in rows:
            w.writerow([r["n"], r["b"], r["c"], r["d"], r["m"],
                        "" if r["orig"] is None else r["orig"], "" if r["v6"] is None else r["v6"],
                        "" if r["match"] is None else r["match"]])
    with open(os.path.join(OUT, "results_n%d.txt" % n), "w") as f:
        wv = int(max([len(str(r["v6"])) for r in rows] + [len(str(r["orig"])) for r in rows] + [10]))
        fmt = lambda t: "not run" if t is None else "%.2f s" % t
        f.write("n = %d, m_list = %s, original: %s, v6: %s\n\n" % (n, M_LIST, fmt(js["orig_seconds"]), fmt(js["v6_seconds"])))
        f.write("%4s %4s %5s %3s  %-*s  %-*s  %s\n" % ("b", "c", "d", "m", wv, "original", wv, "v6", "match"))
        for r in rows:
            f.write("%4d %4d %5d %3d  %-*s  %-*s  %s\n" % (
                r["b"], r["c"], r["d"], r["m"], wv, str(r["orig"]), wv, str(r["v6"]), str(r["match"])))
    return js

# ---------------------------------------------------------------- one computation
def run_one(fn, n, nproc, run):
    n = int(n); nproc = int(nproc)
    log("%-8s n=%d nproc=%d run=%d  starting ..." % (fn, n, nproc, run))
    t0 = time.perf_counter()
    try:
        if fn == "v6":
            d = G2_FC_dict_I_v6(n, M_LIST, X1, Y1, nproc=nproc)
        else:
            d = G2_FC_dict_I(n, M_LIST, X1, Y1)
    except Exception:
        sec = time.perf_counter() - t0
        log("%-8s n=%d FAILED after %.1f s:\n%s" % (fn, n, sec, traceback.format_exc()))
        log_timing(fn if fn == "v6" else "original", n, nproc, run, 0, sec, "failed")
        return None, sec
    sec = time.perf_counter() - t0
    rows = dict_to_rows(d)
    nkeys = len(d)
    log("%-8s n=%d nproc=%d run=%d  finished: %.2f s (%.2f min), %d keys" % (fn, n, nproc, run, sec, sec / 60.0, nkeys))
    log_timing(fn if fn == "v6" else "original", n, nproc, run, nkeys, sec, "ok")
    return rows, sec

def done(kind, n):
    return RESUME and os.path.exists(os.path.join(OUT, "%s_n%d.json" % (kind, int(n))))

# ================================================================ main
log("==== start: m_list = %s, nproc = %d, v6 n = %s, original n = %s ====" % (M_LIST, int(NPROC), V6_N, ORIG_N))

# warm-up (loads modules, starts the process machinery; not logged as a timing)
try:
    G2_FC_dict_I_v6(3, M_LIST, X1, Y1, nproc=int(NPROC))
except Exception:
    log("warm-up failed:\n" + traceback.format_exc())

# ---- part 1: v6, parallel (saved + repeated timings), then serial timings
for n in V6_N:
    n = int(n)
    if done("v6", n):
        log("v6       n=%d already done (RESUME)" % n); write_combined(n); continue
    rows, sec = run_one("v6", n, NPROC, 1)
    if rows is None:
        continue
    save_result("v6", n, NPROC, sec, rows)
    write_combined(n)
    if n <= int(V6_REPEAT_MAXN):
        for run in range(2, int(V6_REPEATS) + 1):
            rows2, sec2 = run_one("v6", n, NPROC, run)
            if rows2 is not None and rows2 != rows:
                log("WARNING: v6 n=%d run %d differs from run 1 !!!" % (n, run))

for n in V6_N:
    n = int(n)
    if n > int(V6_SERIAL_MAXN):
        continue
    already = [r for r in read_timings() if r["function"] == "v6" and r["n"] == n and r["nproc"] == 1]
    if RESUME and already:
        continue
    rows, sec = run_one("v6", n, 1, 1)
    ref = load_result("v6", n)
    if rows is not None and ref is not None and rows != ref[0]:
        log("WARNING: v6 n=%d serial result differs from the parallel result !!!" % n)

# ---- part 2: the original function
for n in ORIG_N:
    n = int(n)
    if done("orig", n):
        log("original n=%d already done (RESUME)" % n); write_combined(n); continue
    rows, sec = run_one("original", n, 1, 1)
    if rows is None:
        continue
    save_result("orig", n, 1, sec, rows)
    js = write_combined(n)
    bad = [r for r in js["rows"] if r["match"] is False]
    log("original n=%d  vs v6: %s  (%d rows compared, %d different)" % (
        n, "IDENTICAL" if (not bad and js["v6_seconds"] is not None) else
        ("v6 not available" if js["v6_seconds"] is None else "DIFFERENT"),
        len([r for r in js["rows"] if r["match"] is not None]), len(bad)))

# ---- part 3: checks + summary
log("---- final checks ----")
coef = {}      # key -> value, over all v6 results: must not depend on n
inconsistent = 0
for n in V6_N:
    r = load_result("v6", n)
    if r is None:
        continue
    for k, val in r[0].items():
        if k in coef and coef[k][0] != val:
            inconsistent += 1
            log("INCONSISTENT: key %s has value %s at n=%d but %s at n=%d" % (k, val, int(n), coef[k][0], coef[k][1]))
        coef.setdefault(k, (val, int(n)))
log("v6 values independent of n for all %d keys: %s" % (len(coef), "yes" if inconsistent == 0 else "NO (%d conflicts)" % inconsistent))

tim = read_timings()
with open(os.path.join(OUT, "SUMMARY.txt"), "w") as f:
    f.write("m_list = %s\n\n" % M_LIST)
    f.write("%4s %5s %14s %14s %14s %12s %s\n" % ("n", "keys", "original (s)", "v6 %dproc (s)" % int(NPROC), "v6 1proc (s)", "speedup", "orig==v6"))
    for n in sorted(set(int(x) for x in V6_N) | set(int(x) for x in ORIG_N)):
        o = [r for r in tim if r["function"] == "original" and r["n"] == n and r["status"] == "ok"]
        v = [r for r in tim if r["function"] == "v6" and r["n"] == n and r["nproc"] == int(NPROC) and r["run"] == 1 and r["status"] == "ok"]
        s = [r for r in tim if r["function"] == "v6" and r["n"] == n and r["nproc"] == 1 and r["status"] == "ok"]
        comb = None
        p = os.path.join(OUT, "results_n%d.json" % n)
        if os.path.exists(p):
            comb = json.load(open(p))
        eq = ""
        nk = ""
        if comb:
            nk = str(len(comb["rows"]))
            cmp_ = [r["match"] for r in comb["rows"] if r["match"] is not None]
            eq = "" if not cmp_ else str(all(cmp_))
        f.write("%4d %5s %14s %14s %14s %12s %s\n" % (
            n, nk, ("%.2f" % o[0]["seconds"]) if o else "-", ("%.2f" % v[0]["seconds"]) if v else "-",
            ("%.2f" % s[0]["seconds"]) if s else "-",
            ("%.0fx" % (o[0]["seconds"] / v[0]["seconds"])) if (o and v and v[0]["seconds"] > 0) else "-", eq))
    f.write("\nv6 values independent of n: %s\n" % ("yes" if inconsistent == 0 else "NO"))
log("summary written to %s" % os.path.join(OUT, "SUMMARY.txt"))
log("==== done ====")
