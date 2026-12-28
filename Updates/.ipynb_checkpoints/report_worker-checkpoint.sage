# report_worker.sage -- ONE computation in a fresh process (so that its memory use is measured on its own).
# Started by run_report_data.py with the environment variables REPORT_FN (I_v6 or E_v5), REPORT_N, REPORT_NPROC, REPORT_OUT.
# Do not run it by hand unless you set those variables.
import os, sys, time, json, glob, traceback
sys.path.insert(0, os.getcwd())
import report_utils as RU

FN = os.environ["REPORT_FN"]
N = int(os.environ["REPORT_N"])
NPROC = int(os.environ.get("REPORT_NPROC", "10"))
OUT = os.environ.get("REPORT_OUT", "report_data")
os.makedirs(os.path.join(OUT, "values"), exist_ok=True)
os.makedirs(os.path.join(OUT, "meta"), exist_ok=True)
VALUES = os.path.join(OUT, "values", "%s_n%d.json" % (FN, N))
META = os.path.join(OUT, "meta", "%s_n%d.json" % (FN, N))

meta = {"function": FN, "n": int(N), "nproc": int(NPROC), "status": "failed"}
try:
    if FN == "I_v6":
        M_LIST = [int(2)]
        load("g2_kernel.pyx")
    else:
        M_LIST = [int(1), int(3), int(5), int(7)]
        load("g2_enum.pyx")
        load("g2_erows.pyx")
        load("g2_efused.pyx")
    load("g2_motives_copy.sage")
    meta["m_list"] = M_LIST
    if FN == "I_v6":
        X1, Y1 = list_to_oct_pair_vec([], [], [], Xoct, Yoct)
        G2_FC_dict_I_v6(3, M_LIST, X1, Y1, nproc=NPROC)          # warm-up (not timed, as in run_all_m2.sage)
    else:
        X1, Y1 = list_to_oct_pair_E([1, 1, -1], [], [-2, 1], Xoct, Yoct)
    meta["rss_before_mb"] = RU.rss_mb_now()                       # memory of the process before the computation
    print("[worker] %s n=%d nproc=%d: starting; memory before the computation %.0f MB" % (FN, N, NPROC, meta["rss_before_mb"]), flush=True)
    t0 = time.perf_counter()
    if FN == "I_v6":
        d = G2_FC_dict_I_v6(N, M_LIST, X1, Y1, nproc=NPROC)
    else:
        d = G2_FC_dict_E_v5(X1, Y1, N, M_LIST, nproc=NPROC, timing=True)
    sec = time.perf_counter() - t0
    meta["seconds"] = float(sec)
    meta["peak_self_mb"] = RU.maxrss_mb(False)                    # peak of this (parent) process, whole life
    meta["peak_child_mb"] = RU.maxrss_mb(True)                    # peak of the largest single worker process
    values = RU.values_from_dict(d)
    meta["keys"] = int(len(values))
    meta["nonzero_keys"] = int(len(RU.nonzero_keys(values)))
    RU.write_json_atomic(VALUES, {"function": FN, "n": int(N), "m_list": M_LIST, "nproc": int(NPROC), "seconds": float(sec), "values": values})
    print("[worker] %s n=%d finished in %.2f s (%.2f min); %d keys, %d nonzero" % (FN, N, sec, sec / 60.0, meta["keys"], meta["nonzero_keys"]), flush=True)
    print("[worker] memory: before %.0f MB, peak of the parent %.0f MB, peak of the largest worker process %.0f MB" % (meta["rss_before_mb"], meta["peak_self_mb"], meta["peak_child_mb"]), flush=True)
    # ---- consistency with everything saved earlier (values of a key do not depend on n)
    files = []
    for f in sorted(glob.glob(os.path.join(OUT, "values", FN + "_n*.json"))):
        if os.path.abspath(f) != os.path.abspath(VALUES):
            files.append(("this run's " + os.path.basename(f), f, None))
    if FN == "I_v6":
        for f in sorted(glob.glob(os.path.join("results_m2", "v6_n*.json"))):
            files.append(("earlier results_m2/" + os.path.basename(f), f, 2))
    else:
        for pat in ("E_v3_n*.json", "E_v5_n*.json"):
            for f in sorted(glob.glob(os.path.join("reference_E", pat))):
                files.append(("reference_E/" + os.path.basename(f), f, None))
    lines = RU.compare_with_saved(values, files)
    bad = [l for l in lines if "PROBLEM" in l]
    for l in lines:
        print("[worker] " + l, flush=True)
    meta["checks"] = lines
    meta["checks_ok"] = bool(len(bad) == 0)
    meta["status"] = "ok"
except BaseException:
    meta["traceback"] = traceback.format_exc()
    print("[worker] FAILED:\n" + meta["traceback"], flush=True)
RU.write_json_atomic(META, meta)
os._exit(int(0) if meta["status"] == "ok" else int(1))   # (the Sage preparser turns a plain 0 or 1 into a Sage Integer, which sys.exit treats as an error message)
