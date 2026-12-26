# test_E_v1.sage -- checks G2_FC_dict_E_v1 against the saved output of the ORIGINAL function and times it.
# Needs: g2_motives_copy.sage with the E_v1 block pasted at the end, and reference_E/E_orig_n4.sobj, E_orig_n5.sobj
# Run:   caffeinate -dims sage test_E_v1.sage
import time, os, json
N_LIST = [4, 5]
M_LIST = [1, 3, 5, 7]
load("g2_motives_copy.sage")
pari.allocatemem(8 * 10**9)
X1_E, Y1_E = list_to_oct_pair_E([1, 1, -1], [], [-2, 1], Xoct, Yoct)
for n in N_LIST:
    n = int(n)
    print("---- n = %d ----" % n, flush=True)
    sv = J_E_2.short_vector_list_up_to_length(n + 1, up_to_sign_flag=False)
    allv = flatten(sv, max_level=1); del sv
    split = vec_list_to_dict2(allv); del allv
    t0 = time.perf_counter()
    new = G2_FC_dict_E_v1(split, X1_E, Y1_E, n, M_LIST, timing=True)
    t1 = time.perf_counter() - t0
    ref = load(os.path.join("reference_E", "E_orig_n%d.sobj" % n))
    bad = [k for k in ref.keys() if new.get(k) != ref[k]] + [k for k in new.keys() if k not in ref]
    t_ref = json.load(open(os.path.join("reference_E", "E_orig_n%d.json" % n)))["seconds"] if os.path.exists(os.path.join("reference_E", "E_orig_n%d.json" % n)) else float('nan')
    print("v1: %.2f s   original: %.1f s   speed-up: %.1fx" % (t1, t_ref, t_ref / t1), flush=True)
    print("keys: %d,  mismatching keys: %d  -> %s" % (len(ref), len(bad), "IDENTICAL" if not bad else "DIFFERENT"), flush=True)
    for k in sorted(ref.keys()):
        if any(z != 0 for z in new[k]): print("   nonzero:", k, [str(z) for z in new[k]], flush=True)
    for k in bad: print("   MISMATCH", k, new.get(k), ref.get(k), flush=True)
    del split, new, ref
