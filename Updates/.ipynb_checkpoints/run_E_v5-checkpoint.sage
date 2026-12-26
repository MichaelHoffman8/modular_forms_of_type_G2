# run_E_v5.sage -- runs G2_FC_dict_E_v5b (checkpointed) for the n listed below, saves each result, checks it against the other saved n.
# Resumable at two levels: a finished n (reference_E/E_v5_n{n}.json exists) is skipped; an unfinished n continues from its
# checkpoint file reference_E/E_v5_n{n}.ckpt (written after every batch).  Just run the same command again after an interruption.
# Needs: g2_motives_copy.sage with the E_v1 ... E_v5 AND E_v5b blocks pasted at the end (in that order), g2_enum.pyx, g2_erows.pyx, g2_efused.pyx.
# Run:   caffeinate -dims sage run_E_v5.sage
import time, os, json, glob, datetime
N_RUN = [10, 11]    # later: 12, 13
NPROC = 10
NBATCH = 60
M_LIST = [1, 3, 5, 7]
OUT = "reference_E"
os.makedirs(OUT, exist_ok=True)
def log(msg):
    line = "%s  %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    open(os.path.join(OUT, "run_E_v5.log"), "a").write(line + "\n")
load("g2_enum.pyx")
load("g2_erows.pyx")
load("g2_efused.pyx")
load("g2_motives_copy.sage")
X1_E, Y1_E = list_to_oct_pair_E([1, 1, -1], [], [-2, 1], Xoct, Yoct)
def read_saved():
    d = {}
    for pat in ("E_v3_n*.json", "E_v5_n*.json"):
        for f in sorted(glob.glob(os.path.join(OUT, pat))):
            try:
                j = json.load(open(f))
                m = int(os.path.basename(f).split("_n")[1][:-len(".json")])
                d[m] = j["values"] if "values" in j else j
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
    path = os.path.join(OUT, "E_v5_n%d.json" % n)
    ckpt = os.path.join(OUT, "E_v5_n%d.ckpt" % n)
    if is_done(path):
        log("n=%d already done, skipping" % n); continue
    log("==== n = %d, %d processes, %d batches%s ====" % (n, NPROC, NBATCH, " (checkpoint found)" if os.path.exists(ckpt) else ""))
    t0 = time.perf_counter()
    try:
        res = G2_FC_dict_E_v5b(X1_E, Y1_E, n, M_LIST, ckpt, nproc=NPROC, nbatch=NBATCH, timing=True)
    except (OverflowError, RuntimeError, ValueError) as e:
        log("STOPPED at n=%d: %s" % (n, str(e)[:600])); break
    dt = time.perf_counter() - t0
    vals = {str(k): [str(z) for z in v] for k, v in res.items()}
    try:
        save(res, os.path.join(OUT, "E_v5_n%d.sobj" % n))
    except Exception as e:
        log("(sobj save failed: %r)" % (e,))
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"n": int(n), "m_list": [int(m) for m in M_LIST], "seconds": float(dt), "values": vals}, fh, indent=1, default=str)
    os.replace(tmp, path)
    log("n=%d finished (this session %.1f s = %.1f min), saved to %s" % (n, dt, dt / 60.0, path))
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
