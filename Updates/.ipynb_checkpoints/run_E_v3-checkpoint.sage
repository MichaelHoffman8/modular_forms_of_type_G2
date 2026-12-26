# run_E_v3.sage -- runs G2_FC_dict_E_v3 for the n listed below, saves each result, checks it against lower n.
# Resumable: an n whose reference_E/E_v3_n{n}.json already exists is skipped.
# Needs the same files as test_E_v3.sage.   Run:   caffeinate -dims sage run_E_v3.sage
import time, os, json, glob, datetime
N_RUN = [8, 9]      # finished n are skipped
NPROC = 10
M_LIST = [1, 3, 5, 7]
OUT = "reference_E"
os.makedirs(OUT, exist_ok=True)
def log(msg):
    line = "%s  %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    open(os.path.join(OUT, "run_E_v3.log"), "a").write(line + "\n")
load("g2_enum.pyx")
load("g2_motives_copy.sage")
X1_E, Y1_E = list_to_oct_pair_E([1, 1, -1], [], [-2, 1], Xoct, Yoct)
def read_saved():
    d = {}
    for f in glob.glob(os.path.join(OUT, "E_v3_n*.json")):
        try:
            j = json.load(open(f))
            m = int(os.path.basename(f)[len("E_v3_n"):-len(".json")])
            d[m] = j["values"] if "values" in j else j      # new format, or the flat format written by test_E_v3.sage
        except Exception as e:
            log("(ignoring unreadable file %s: %r)" % (f, e))
    return d
def is_done(path):
    try:
        j = json.load(open(path))
        return "values" in j and len(j["values"]) > 0
    except Exception:
        return False
for n in N_RUN:
    n = int(n)
    path = os.path.join(OUT, "E_v3_n%d.json" % n)
    if is_done(path):
        log("n=%d already done, skipping" % n); continue
    if os.path.exists(path):
        log("n=%d: found an unreadable/incomplete file, it will be recomputed" % n)
    log("==== n = %d, %d processes ====" % (n, NPROC))
    t0 = time.perf_counter()
    try:
        res = G2_FC_dict_E_v3(X1_E, Y1_E, n, M_LIST, nproc=NPROC, timing=True)
    except (OverflowError, RuntimeError) as e:
        log("STOPPED at n=%d: %s" % (n, str(e)[:600])); break
    dt = time.perf_counter() - t0
    vals = {str(k): [str(z) for z in v] for k, v in res.items()}
    try:
        save(res, os.path.join(OUT, "E_v3_n%d.sobj" % n))                                  # raw Sage object, saved first
    except Exception as e:
        log("(sobj save failed: %r)" % (e,))
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"n": int(n), "m_list": [int(m) for m in M_LIST], "seconds": float(dt), "values": vals}, fh, indent=1, default=str)
    os.replace(tmp, path)                                                                  # the readable file appears only when complete
    log("n=%d finished in %.1f s (%.1f min), saved to %s" % (n, dt, dt / 60.0, path))
    log("nonzero keys: %s" % ([k for k, v in vals.items() if any(z != '0' for z in v)],))
    try:
        saved = read_saved()
        for m in sorted(saved):
            if m != n:
                shared = [k for k in saved[m] if k in vals]
                changed = [k for k in shared if vals[k] != saved[m][k]]
                log("compared with the saved n=%d result: %d shared keys, %d differ -> %s" % (m, len(shared), len(changed), "OK" if not changed else "PROBLEM"))
    except Exception as e:
        log("(comparison with earlier results skipped: %r)" % (e,))
log("done")
