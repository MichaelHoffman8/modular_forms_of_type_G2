# test_E_v5.sage -- checks G2_FC_dict_E_v5 (fused C enumeration + kernel, half-space symmetry) against every earlier result, and times it.
# Needs: g2_motives_copy.sage with the E_v1, E_v2, E_v3, E_v4 AND E_v5 blocks pasted at the end (in that order),
#        g2_enum.pyx, g2_erows.pyx and g2_efused.pyx in this folder, reference_E/E_orig_n4.sobj, E_orig_n5.sobj, E_v3_n7.json, E_v3_n8.json.
# Run:   caffeinate -dims sage test_E_v5.sage
import time, os, json, resource, sys
NPROC = 10
N_LIST = [4, 5, 6, 7, 8]    # add 9 (v3 needed 20.4 min) once these pass
M_LIST = [1, 3, 5, 7]
v4_seconds = {6: 2.9, 7: 13.55, 8: 71.35}
v3_seconds = {6: 8.42, 7: 39.86, 8: 302.54, 9: 1221.69}      # enumeration+arithmetic times of E_v3, from your runs
load("g2_enum.pyx")
load("g2_erows.pyx")
load("g2_efused.pyx")
load("g2_motives_copy.sage")
X1_E, Y1_E = list_to_oct_pair_E([1, 1, -1], [], [-2, 1], Xoct, Yoct)
NB6 = {(0, -3, -1): ['0', '0', '379277575801425/256*t - 17240402788875/32', '17773555078772510535/32768*t + 508869875032264820655/65536'],
       (0, -3, 1): ['0', '0', '-379277575801425/256*t + 17240402788875/32', '-17773555078772510535/32768*t - 508869875032264820655/65536'],
       (1, -2, -1): ['0', '0', '-54182510828775/256*t + 2462914684125/32', '846359765655833835/32768*t + 24231898811060229555/65536']}
def saved_v3(n):
    f = os.path.join("reference_E", "E_v3_n%d.json" % n)
    if not os.path.exists(f): return None
    j = json.load(open(f))
    return j["values"] if "values" in j else j
for n in N_LIST:
    n = int(n)
    print("---- n = %d ----" % n, flush=True)
    t0 = time.perf_counter()
    new = G2_FC_dict_E_v5(X1_E, Y1_E, n, M_LIST, nproc=NPROC, timing=True)
    t1 = time.perf_counter() - t0
    vals = {str(k): [str(z) for z in v] for k, v in new.items()}
    print("v5 total: %.2f s" % t1, flush=True)
    if n in v4_seconds:
        print("   (v4 took %.2f s)" % v4_seconds[n], flush=True)
    if n in v3_seconds:
        print("   (v3 enumeration+arithmetic took %.1f s)" % v3_seconds[n], flush=True)
    if n in (4, 5):
        ref = load(os.path.join("reference_E", "E_orig_n%d.sobj" % n))
        bad = [k for k in ref.keys() if new.get(k) != ref[k]] + [k for k in new.keys() if k not in ref]
        print("compared with the saved output of the ORIGINAL function: %d mismatching keys -> %s" % (len(bad), "IDENTICAL" if not bad else "DIFFERENT"), flush=True)
    if n == 6:
        bad = [k for k, v in new.items() if [str(z) for z in v] != NB6.get(k, ['0', '0', '0', '0'])]
        print("compared with the n=6 output of the author's notebook: %d mismatching keys -> %s" % (len(bad), "IDENTICAL" if not bad else "DIFFERENT"), flush=True)
    s3 = saved_v3(n)
    if s3 is not None:
        bad = [k for k in s3 if vals.get(k) != s3[k]] + [k for k in vals if k not in s3]
        print("compared with the saved E_v3 result: %d mismatching keys -> %s" % (len(bad), "IDENTICAL" if not bad else "DIFFERENT"), flush=True)
    print("   nonzero keys:", [k for k, v in vals.items() if any(z != '0' for z in v)], flush=True)
    del new
