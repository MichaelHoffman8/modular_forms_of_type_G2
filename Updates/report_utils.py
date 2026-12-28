# report_utils.py -- plain-Python helpers for run_report_data.py / report_worker.sage (no Sage syntax in here on purpose)
import os, sys, json, glob, subprocess, resource, datetime

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def log(msg):
    print("%s  %s" % (now(), msg), flush=True)

def rss_mb_now(pid=None):
    """current resident size of a process in MB (via ps; works on macOS and Linux)"""
    pid = os.getpid() if pid is None else pid
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).split()
        return float(out[0]) / 1024.0
    except Exception:
        return float("nan")

def maxrss_mb(children=False):
    """peak resident size so far, in MB.  children=True: the largest single finished child process"""
    who = resource.RUSAGE_CHILDREN if children else resource.RUSAGE_SELF
    v = float(resource.getrusage(who).ru_maxrss)
    return v / 1048576.0 if sys.platform == "darwin" else v / 1024.0     # macOS: bytes, Linux: KB

def values_from_dict(d):
    """{(b,c,d): vector} -> {"(b, c, d)": [str, ...]}"""
    out = {}
    for k, v in d.items():
        key = tuple(int(z) for z in k)
        out[str(key)] = [str(z) for z in v]
    return out

def nonzero_keys(values):
    return [k for k, v in values.items() if any(z != "0" for z in v)]

def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, path)

def read_values_file(path, m_index=None, m_wanted=None):
    """read a saved result in any of the formats used so far; returns {"(b, c, d)": [str,...]} or None"""
    try:
        j = json.load(open(path))
    except Exception:
        return None
    if isinstance(j, dict) and "values" in j:
        return j["values"]
    if isinstance(j, dict) and "rows" in j:          # old results_m2/v6_n*.json: rows b,c,d,m,value
        out = {}
        for r in j["rows"]:
            if m_wanted is not None and int(r["m"]) != int(m_wanted):
                continue
            v = r.get("value", r.get("v6"))
            out[str((int(r["b"]), int(r["c"]), int(r["d"])))] = [str(v)]
        return out
    if isinstance(j, dict):
        return j
    return None

def compare_with_saved(values, files):
    """values: dict of this run; files: list of (label, path, m_wanted).  Returns a list of text lines."""
    lines = []
    for label, path, mw in files:
        saved = read_values_file(path, m_wanted=mw)
        if saved is None:
            continue
        shared = [k for k in saved if k in values]
        diff = [k for k in shared if values[k] != saved[k]]
        lines.append("compared with %s: %d shared keys, %d differ -> %s" % (label, len(shared), len(diff), "OK" if not diff else "PROBLEM " + str(diff[:5])))
    return lines
