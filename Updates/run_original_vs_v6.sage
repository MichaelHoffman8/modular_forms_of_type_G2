import os, sys, time, csv, json

load("g2_kernel.pyx")
load("copy_6.sage")
X1, Y1 = list_to_oct_pair_vec([], [], [], Xoct, Yoct)
m_list = [0, 1, 2, 3, 4]

# which n to run: from the command line (e.g.  sage run_original_vs_v6.sage 6 7), else 3..7
ns = [int(a) for a in sys.argv[1:] if a.isdigit()] or [3, 4, 5, 6, 7]

os.makedirs("reference", exist_ok=True)
LOG = "reference/original_vs_v6_log.txt"

def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S  ") + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")

def parts(c):
    """an element of K = Q(i) as (real part, imaginary part), both as exact strings like '726' or '1/2'"""
    a, b = K(c).list()
    return str(QQ(a)), str(QQ(b))

def fmt(c):
    """readable form: 726, -336, 1/2+3i, ..."""
    a, b = [QQ(z) for z in K(c).list()]
    if b == 0:
        return str(a)
    return "%s%s%si" % (a, "+" if b > 0 else "-", abs(b))

def write_comparison(n, r_orig, r_v6, t_orig, t_v6):
    n = int(n)
    keys = sorted(set(r_orig.keys()) | set(r_v6.keys()), key=lambda k: tuple(int(z) for z in k))
    rows = []
    for k in keys:
        kk = tuple(int(z) for z in k)
        vo = r_orig.get(k)
        v6 = r_v6.get(k)
        for j, m in enumerate(m_list):
            co = vo[j] if vo is not None else None
            c6 = v6[j] if v6 is not None else None
            rows.append({
                "n": n, "b": kk[0], "c": kk[1], "d": kk[2], "m": int(m),
                "orig": fmt(co) if co is not None else "MISSING",
                "v6": fmt(c6) if c6 is not None else "MISSING",
                "orig_re": parts(co)[0] if co is not None else None,
                "orig_im": parts(co)[1] if co is not None else None,
                "v6_re": parts(c6)[0] if c6 is not None else None,
                "v6_im": parts(c6)[1] if c6 is not None else None,
                "match": (co is not None and c6 is not None and co == c6),
            })
    base = "reference/compare_n%d" % n
    # CSV
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "b", "c", "d", "m", "orig", "v6", "match",
                                           "orig_re", "orig_im", "v6_re", "v6_im"])
        w.writeheader()
        w.writerows(rows)
    # JSON
    with open(base + ".json", "w") as f:
        json.dump({"n": n, "m_list": [int(m) for m in m_list],
                   "time_original_s": t_orig, "time_v6_s": t_v6,
                   "num_keys_original": len(r_orig), "num_keys_v6": len(r_v6),
                   "all_match": all(r["match"] for r in rows),
                   "rows": rows}, f, indent=1)
    # aligned text table
    with open(base + ".txt", "w") as f:
        f.write("n = %d    m_list = %s\n" % (n, [int(m) for m in m_list]))
        f.write("original: %s s (%d keys)    v6: %.2f s (%d keys)    all match: %s\n\n" %
                ("%.1f" % t_orig if t_orig is not None else "n/a", len(r_orig), t_v6, len(r_v6),
                 all(r["match"] for r in rows)))
        wo = int(max([len(r["orig"]) for r in rows] + [8]))
        w6 = int(max([len(r["v6"]) for r in rows] + [8]))
        f.write("%-14s %3s  %-*s  %-*s  %s\n" % ("key (b,c,d)", "m", wo, "original", w6, "v6", "match"))
        f.write("-" * (14 + 3 + wo + w6 + 14) + "\n")
        last = None
        for r in rows:
            kstr = "(%d,%d,%d)" % (r["b"], r["c"], r["d"])
            f.write("%-14s %3d  %-*s  %-*s  %s\n" % (kstr if kstr != last else "", r["m"], wo, r["orig"], w6, r["v6"],
                                                      "ok" if r["match"] else "DIFFERENT"))
            last = kstr
    return rows

log("==== start: n = %s, m_list = %s ====" % (ns, m_list))

for n in [int(z) for z in ns]:
    # --- v6 (fast) ---
    t = walltime()
    r_v6 = G2_FC_dict_I_v6(n, m_list, X1, Y1, nproc=10)
    t_v6 = walltime(t)
    save(r_v6, "reference/v6_n%d" % n)
    log("n=%d  v6 (10 processes): %.2f s, %d keys" % (n, t_v6, len(r_v6)))

    # --- original (slow); reuse the saved result if this script already finished it ---
    fo = "reference/orig_n%d.sobj" % n
    meta = "reference/orig_n%d_time.txt" % n
    if os.path.exists(fo):
        r_orig = load(fo)
        t_orig = float(open(meta).read()) if os.path.exists(meta) else None
        log("n=%d  original: loaded saved result %s" % (n, fo))
    else:
        t = walltime()
        r_orig = G2_FC_dict_I(n, m_list, X1, Y1)
        t_orig = walltime(t)
        save(r_orig, "reference/orig_n%d" % n)
        with open(meta, "w") as f:
            f.write(str(t_orig))
        log("n=%d  original: %.1f s, %d keys, speedup v6 vs original: %.0fx" % (n, t_orig, len(r_orig), t_orig / max(t_v6, 1e-9)))

    # --- compare and write the full tables ---
    rows = write_comparison(n, r_orig, r_v6, t_orig, t_v6)
    same = (r_orig == r_v6)
    log("n=%d  original == v6 : %s   (tables written to reference/compare_n%d.csv/.json/.txt)" % (n, same, n))
    if not same:
        bad = [r for r in rows if not r["match"]]
        log("n=%d  MISMATCH in %d of %d entries; first: %s" % (n, len(bad), len(rows), bad[:3]))

log("==== done ====")