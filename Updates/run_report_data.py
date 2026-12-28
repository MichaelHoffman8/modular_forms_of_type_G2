# run_report_data.py -- recomputes the data for the two reports and logs time and memory of every run.
#
#   Part 1:  G2_FC_dict_E_v5   for m_list = [1,3,5,7] and n = 3,...,10
#   Part 2:  G2_FC_dict_I_v6   for m_list = [2]       and n = 3,...,14
#
# Run (from the folder with g2_motives_copy.sage, g2_kernel.pyx, g2_enum.pyx, g2_erows.pyx, g2_efused.pyx,
# report_worker.sage and report_utils.py), with the conda environment "sage" active:
#       caffeinate -dims python3 run_report_data.py
# Every computation runs in its own fresh  sage report_worker.sage  process, so that its memory use is measured on its
# own.  The whole script takes about 2 hours (n=14 of the I function alone is ~1 h).  It can be stopped and started
# again: finished (function, n) pairs are skipped (RESUME = True).
#
# Output folder report_data/ :
#   summary.csv        one line per run: time, keys, memory columns (see below)
#   SUMMARY.txt        the same as two readable tables + the consistency checks
#   run_report_data.log  the log
#   values/<fn>_n<n>.json   the computed coefficients   meta/<fn>_n<n>.json   everything measured for the run
#   out/<fn>_n<n>.out       the complete screen output of the run
#
# Memory columns (all in MB = 2^20 bytes):
#   before_mb    memory of the process after loading the code, before the computation starts (the baseline)
#   parent_peak_mb  peak memory of the main process during its whole life (baseline included)
#   worker_peak_mb  peak memory of the largest single worker process (10 forked workers; 0 if none)
#   tree_peak_mb    peak of the SUM of the memory of the main process and all its workers, sampled every 0.5 s.
#                   Forked workers share most pages with the parent, so this sum overstates the real use.
#   tree_single_peak_mb  peak of the largest single process in the tree at the sampled moments.
import os, sys, re, csv, json, time, glob, threading, subprocess, datetime

# ============================ settings =====================================
NPROC   = 10
E_N     = list(range(3, 11))          # E_v5:  n = 3..10
I_N     = list(range(3, 15))          # I_v6:  n = 3..14
OUT     = "report_data"
RESUME  = True
SAGE    = os.environ.get("REPORT_SAGE", "sage")
WORKER  = "report_worker.sage"
SAMPLE_SECONDS = 0.5
# ===========================================================================

for sub in ("values", "meta", "out"):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
LOGFILE = os.path.join(OUT, "run_report_data.log")
SUMMARY_CSV = os.path.join(OUT, "summary.csv")
FIELDS = ["timestamp", "function", "n", "m_list", "nproc", "status", "seconds", "work_seconds", "vectors", "key_contributions",
          "keys", "nonzero_keys", "before_mb", "parent_peak_mb", "worker_peak_mb", "tree_peak_mb", "tree_single_peak_mb",
          "wall_seconds_incl_loading", "checks_ok"]

def log(msg):
    line = "%s  %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOGFILE, "a") as f:
        f.write(line + "\n")

def process_table():
    out = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="]).decode().split("\n")
    tab = {}
    for l in out:
        p = l.split()
        if len(p) == 3:
            try:
                tab[int(p[0])] = (int(p[1]), int(p[2]))
            except ValueError:
                pass
    return tab

class Sampler(threading.Thread):
    """samples the memory of a process and all its descendants"""
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid; self.stop_flag = False; self.peak_sum = 0.0; self.peak_single = 0.0
    def run(self):
        while not self.stop_flag:
            try:
                tab = process_table()
                kids = {self.pid}
                changed = True
                while changed:
                    changed = False
                    for p, (pp, rss) in tab.items():
                        if pp in kids and p not in kids:
                            kids.add(p); changed = True
                rss = [tab[p][1] / 1024.0 for p in kids if p in tab]
                if rss:
                    self.peak_sum = max(self.peak_sum, sum(rss)); self.peak_single = max(self.peak_single, max(rss))
            except Exception:
                pass
            time.sleep(SAMPLE_SECONDS)

def meta_path(fn, n):
    return os.path.join(OUT, "meta", "%s_n%d.json" % (fn, n))

def is_done(fn, n):
    try:
        j = json.load(open(meta_path(fn, n)))
        return j.get("status") == "ok" and os.path.exists(os.path.join(OUT, "values", "%s_n%d.json" % (fn, n)))
    except Exception:
        return False

SHOW = re.compile(r"^\[worker\]|^E_v5:|Traceback|Error")
E_LINE = re.compile(r"enumeration\+kernel ([0-9.]+) s; vectors (\d+), key contributions (\d+)")

def run_one(fn, n):
    log("==== %s  n=%d  (%d processes) ====" % (fn, n, NPROC))
    env = dict(os.environ, REPORT_FN=fn, REPORT_N=str(n), REPORT_NPROC=str(NPROC), REPORT_OUT=OUT, PYTHONUNBUFFERED="1")
    t0 = time.time()
    outfile = os.path.join(OUT, "out", "%s_n%d.out" % (fn, n))
    work = vec = contrib = None
    with open(outfile, "w") as fo:
        proc = subprocess.Popen([SAGE, WORKER], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        smp = Sampler(proc.pid); smp.start()
        for line in proc.stdout:
            fo.write(line); fo.flush()
            m = E_LINE.search(line)
            if m:
                work, vec, contrib = float(m.group(1)), int(m.group(2)), int(m.group(3))
            if SHOW.search(line):
                log("   " + line.rstrip())
        rc = proc.wait()
        smp.stop_flag = True; smp.join(timeout=2)
    wall = time.time() - t0
    try:
        meta = json.load(open(meta_path(fn, n)))
    except Exception:
        meta = {"status": "failed"}
    ok = (meta.get("status") == "ok")      # the worker writes meta/<fn>_n<n>.json only after a complete, checked run
    row = {"timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "function": fn, "n": n,
           "m_list": " ".join(str(m) for m in meta.get("m_list", [])), "nproc": NPROC, "status": "ok" if ok else "failed",
           "seconds": "%.3f" % meta["seconds"] if "seconds" in meta else "",
           "work_seconds": "" if work is None else "%.3f" % work, "vectors": "" if vec is None else vec,
           "key_contributions": "" if contrib is None else contrib,
           "keys": meta.get("keys", ""), "nonzero_keys": meta.get("nonzero_keys", ""),
           "before_mb": "%.0f" % meta["rss_before_mb"] if "rss_before_mb" in meta else "",
           "parent_peak_mb": "%.0f" % meta["peak_self_mb"] if "peak_self_mb" in meta else "",
           "worker_peak_mb": "%.0f" % meta["peak_child_mb"] if "peak_child_mb" in meta else "",
           "tree_peak_mb": "%.0f" % smp.peak_sum, "tree_single_peak_mb": "%.0f" % smp.peak_single,
           "wall_seconds_incl_loading": "%.1f" % wall, "checks_ok": meta.get("checks_ok", "")}
    new = not os.path.exists(SUMMARY_CSV)
    with open(SUMMARY_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    if ok:
        log("%s n=%d: %s s, memory before %s MB, parent peak %s MB, largest worker %s MB, tree sum peak %.0f MB; checks %s" % (
            fn, n, row["seconds"], row["before_mb"], row["parent_peak_mb"], row["worker_peak_mb"], smp.peak_sum,
            "OK" if meta.get("checks_ok") else "PROBLEM (see out/ file)"))
    else:
        log("%s n=%d FAILED (exit code %s); see %s" % (fn, n, rc, outfile))
    return ok

def write_summary():
    rows = []
    if os.path.exists(SUMMARY_CSV):
        rows = list(csv.DictReader(open(SUMMARY_CSV)))
    last = {}
    for r in rows:                      # the last successful line of each (function, n) wins
        if r["status"] == "ok":
            last[(r["function"], int(r["n"]))] = r
    with open(os.path.join(OUT, "SUMMARY.txt"), "w") as f:
        for fn, title in (("E_v5", "G2_FC_dict_E_v5, m_list = [1,3,5,7]"), ("I_v6", "G2_FC_dict_I_v6, m_list = [2]")):
            f.write(title + "\n")
            f.write("%3s %9s %10s %15s %17s %5s %5s | %7s %9s %9s %9s %9s\n" % (
                "n", "total s", "work s", "vectors", "key contrib.", "keys", "nonz", "before", "parent", "worker", "tree sum", "tree max"))
            for (g, n) in sorted(k for k in last if k[0] == fn):
                r = last[(g, n)]
                f.write("%3d %9s %10s %15s %17s %5s %5s | %7s %9s %9s %9s %9s\n" % (
                    n, r["seconds"], r["work_seconds"] or "-", r["vectors"] or "-", r["key_contributions"] or "-",
                    r["keys"], r["nonzero_keys"], r["before_mb"], r["parent_peak_mb"], r["worker_peak_mb"], r["tree_peak_mb"], r["tree_single_peak_mb"]))
            f.write("(memory columns in MB; 'work s' = enumeration + arithmetic only, E function only; total s includes the set-up)\n\n")
        f.write("consistency checks (values of a key must not depend on n; every run compared with all other saved runs):\n")
        for (g, n) in sorted(last):
            f.write("  %s n=%d: %s\n" % (g, n, "OK" if last[(g, n)]["checks_ok"] in ("True", True) else "see meta/%s_n%d.json" % (g, n)))

def main():
    log("==== start: E_v5 n=%s, I_v6 n=%s, %d processes ====" % (E_N, I_N, NPROC))
    jobs = [("E_v5", n) for n in E_N] + [("I_v6", n) for n in I_N]
    for fn, n in jobs:
        if RESUME and is_done(fn, n):
            log("%s n=%d already done, skipping" % (fn, n)); continue
        run_one(fn, n)
        write_summary()
    write_summary()
    log("==== done; tables in %s ====" % os.path.join(OUT, "SUMMARY.txt"))

if __name__ == "__main__":
    main()
