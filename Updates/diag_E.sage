# diag_E.sage  --  measurements for speeding up G2_FC_dict_E
# ---------------------------------------------------------------------------
# Run from the folder that contains g2_motives_copy.sage (the unchanged original file is fine):
#       caffeinate -dims sage diag_E.sage
# It does NOT change any function.  For each n in N_LIST it
#   1. times the short-vector enumeration, the flatten, and vec_list_to_dict2   (+ peak memory)
#   2. counts the vectors, the groups (keys of the splitting dictionary) and the loop iterations
#   3. samples the integer part (B,C,D) of the loop to see how many iterations hit a valid key
#   4. times the ORIGINAL G2_FC_dict_E and saves its output as a reference (JSON of strings)
#   5. (only for n <= PROFILE_MAXN) runs cProfile on the original function
# Everything is logged to  reference_E/E_diag.log  and  reference_E/E_diag.csv .
# n=4 takes about a minute, n=5 about 10 minutes (the author's laptop: ~7 min for the FC loop).
# ---------------------------------------------------------------------------
import os, sys, time, json, random, resource, datetime, cProfile, pstats, io

N_LIST        = [4, 5]            # add 6 only if you have the memory and ~2.5 hours
M_LIST        = [1, 3, 5, 7]      # as in the notebook: weights 5, 7, 9, 11
PARI_MEM      = 8 * 10**9         # PARI stack (the notebook used 40 GB; 8 GB is enough for n <= 5)
PROFILE_MAXN  = 4
SAMPLE_ITERS  = 200000            # iterations sampled for the (B,C,D) statistics
OUT           = "reference_E"

os.makedirs(OUT, exist_ok=True)
def log(msg):
    line = "%s  %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(OUT, "E_diag.log"), "a") as f:
        f.write(line + "\n")
def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (r / 1e9) if sys.platform == "darwin" else (r / 1e6)      # macOS: bytes, Linux: kB

load("g2_motives_copy.sage")
pari.allocatemem(PARI_MEM)
X1_E, Y1_E = list_to_oct_pair_E([1, 1, -1], [], [-2, 1], Xoct, Yoct)     # as in the notebook
log("==== start, N_LIST = %s, m_list = %s ====" % (N_LIST, M_LIST))

csvpath = os.path.join(OUT, "E_diag.csv")
if not os.path.exists(csvpath):
    open(csvpath, "w").write("n,short_vec_s,flatten_s,dict_s,fc_s,n_vectors,n_groups,n_iterations,hit_fraction,max_rss_gb\n")

for n in N_LIST:
    n = int(n)
    log("---- n = %d ----" % n)
    t0 = time.perf_counter()
    short_vecs = J_E_2.short_vector_list_up_to_length(n + 1, up_to_sign_flag=False)
    t_sv = time.perf_counter() - t0
    t0 = time.perf_counter()
    all_short_vecs = flatten(short_vecs, max_level=1)
    t_fl = time.perf_counter() - t0
    n_vec = len(all_short_vecs)
    log("short vectors: %.1f s, flatten: %.1f s, number of vectors = %d   (max RSS so far %.2f GB)" % (t_sv, t_fl, n_vec, rss_gb()))
    log("vectors per norm 0..%d: %s" % (n, [len(s) for s in short_vecs]))
    del short_vecs

    t0 = time.perf_counter()
    split = vec_list_to_dict2(all_short_vecs)
    t_dict = time.perf_counter() - t0
    n_groups = len(split)
    n_iter = sum(len(v) - 1 for v in split.values())
    sizes = sorted(len(v) - 1 for v in split.values())
    log("vec_list_to_dict2: %.1f s;  groups = %d,  loop iterations (vectors with B in {0,1}) = %d  (%.1f%% of all vectors)" % (
        t_dict, n_groups, n_iter, 100.0 * n_iter / n_vec))
    log("group sizes: min %d, median %d, max %d   (max RSS so far %.2f GB)" % (sizes[0], sizes[len(sizes)//2], sizes[-1], rss_gb()))
    del all_short_vecs

    # ---- sample the integer part (B,C,D) of the loop: how many iterations hit a valid key?
    coeff_dict = initialize_dict4(n, 1)
    beta_vec = octonion_to_vector(beta_oct, coxETFK, -1)
    beta_star_vec = -octonion_to_vector(beta_oct_p_1, coxETFK, -1)
    beta_pair = beta_vec * Q_E8_gram
    beta_star_pair = beta_star_vec * Q_E8_gram
    beta_trilinear = matrix_list_to_matrix(t3_cox_trilinear2, beta_vec)
    random.seed(int(1))
    keys_list = list(split.keys()); random.shuffle(keys_list)
    done = 0; hits = 0; distinct = set(); t0 = time.perf_counter()
    for key in keys_list:
        vec_list = split[key]; vec1_long = vec_list[0]
        c1, c2, c3, x1 = vec1_long[0], vec1_long[1], vec1_long[2], vec1_long[3:11]
        nx1 = 1/2 * x1 * Q_E8_gram * x1
        B0 = pair_E_sharp[0:11] * vec1_long
        C0 = 2*(c1*c2 + c2*c3 + c3*c1 - nx1) - c1*beta_pair*x1
        D0 = c1*(c2*c3 - nx1)
        beta_trilinear_vec1 = beta_trilinear * x1; vec1_beta_trilinear = x1 * beta_trilinear
        vec1_trilinear = matrix_list_to_matrix(t3_cox_trilinear2, x1)
        for p in range(1, len(vec_list)):
            vecp = vec_list[p]; vec2 = vecp[0:8]; vec3 = vecp[8:16]
            nx2 = 1/2 * vec2 * Q_E8_gram * vec2; nx3 = 1/2 * vec3 * Q_E8_gram * vec3
            B = B0 + beta_star_pair * (vec2 + vec3)
            C2 = -2*(nx2 + nx3) + vec2 * beta_trilinear * vec3
            C1 = beta_pair*(-c2*vec2 - c3*vec3) + vec3*beta_trilinear_vec1 + vec1_beta_trilinear*vec2
            C = C0 + C1 + C2
            D = D0 - c2*nx2 - c3*nx3 + vec2 * vec1_trilinear * vec3
            done += 1
            if (B, C, D) in coeff_dict:
                hits += 1; distinct.add((int(B), int(C), int(D)))
        if done >= SAMPLE_ITERS:
            break
    t_s = time.perf_counter() - t0
    log("distinct keys seen in sample (first 10): %s" % sorted(distinct)[:10])
    hit_frac = hits / max(done, 1)
    log("sample of %d iterations (integer part only, %.1f s = %.0f microseconds per iteration): %d hit a valid key (%.1f%%), %d distinct keys seen" % (
        done, t_s, 1e6 * t_s / max(done, 1), hits, 100.0 * hit_frac, len(distinct)))

    # ---- the original function: time + reference output
    t0 = time.perf_counter()
    res = G2_FC_dict_E(split, X1_E, Y1_E, n, M_LIST)
    t_fc = time.perf_counter() - t0
    log("ORIGINAL G2_FC_dict_E: %.1f s (%.2f min)   (max RSS %.2f GB)" % (t_fc, t_fc / 60.0, rss_gb()))
    save(res, os.path.join(OUT, "E_orig_n%d.sobj" % n))
    ref = {"n": n, "m_list": [int(m) for m in M_LIST], "seconds": t_fc,
           "rows": [{"b": int(k[0]), "c": int(k[1]), "d": int(k[2]), "values": [str(z) for z in v]} for k, v in sorted(res.items())]}
    json.dump(ref, open(os.path.join(OUT, "E_orig_n%d.json" % n), "w"), indent=1)
    nz = [(k, [str(z) for z in v]) for k, v in sorted(res.items()) if any(z != 0 for z in v)]
    log("nonzero keys: %d of %d" % (len(nz), len(res)))
    for k, v in nz: log("   %s -> %s" % (k, v))

    if n <= PROFILE_MAXN:
        pr = cProfile.Profile(); pr.enable()
        G2_FC_dict_E(split, X1_E, Y1_E, n, M_LIST)
        pr.disable()
        s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(18)
        log("cProfile of the original function (top 18 by own time):\n" + s.getvalue())

    open(csvpath, "a").write("%d,%.2f,%.2f,%.2f,%.2f,%d,%d,%d,%.4f,%.2f\n" % (
        n, t_sv, t_fl, t_dict, t_fc, n_vec, n_groups, n_iter, hit_frac, rss_gb()))
    del split, res
log("==== done ====")
