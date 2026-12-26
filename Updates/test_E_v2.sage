# test_E_v2.sage -- checks G2_FC_dict_E_v2 (no short-vector list, no dictionary) and times it.
# Needs: g2_motives_copy.sage with the E_v1 AND E_v2 blocks pasted at the end, g2_enum.pyx in this folder,
#        reference_E/E_orig_n4.sobj and E_orig_n5.sobj (made by diag_E.sage).
# Run:   caffeinate -dims sage test_E_v2.sage
import time, os, json, resource, sys
N_LIST = [4, 5, 6]          # n = 6 is checked against the output saved in the author's notebook
M_LIST = [1, 3, 5, 7]
EXPECT_VECS = {4: 121215, 5: 1618815, 6: 18351999}
EXPECT_ROWS = {4: 118756, 5: 867556}
load("g2_enum.pyx")
load("g2_motives_copy.sage")
X1_E, Y1_E = list_to_oct_pair_E([1, 1, -1], [], [-2, 1], Xoct, Yoct)
def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (r / 1e9) if sys.platform == "darwin" else (r / 1e6)
# the output of the original function at n = 6, copied from the author's notebook
NB6 = {(0, -3, -1): ['0', '0', '379277575801425/256*t - 17240402788875/32', '17773555078772510535/32768*t + 508869875032264820655/65536'],
       (0, -3, 1): ['0', '0', '-379277575801425/256*t + 17240402788875/32', '-17773555078772510535/32768*t - 508869875032264820655/65536'],
       (1, -2, -1): ['0', '0', '-54182510828775/256*t + 2462914684125/32', '846359765655833835/32768*t + 24231898811060229555/65536']}
for n in N_LIST:
    n = int(n)
    print("---- n = %d ----" % n, flush=True)
    t0 = time.perf_counter()
    new = G2_FC_dict_E_v2(X1_E, Y1_E, n, M_LIST, timing=True)
    t1 = time.perf_counter() - t0
    print("v2 total: %.2f s,  peak memory so far %.2f GB" % (t1, rss_gb()), flush=True)
    if n in EXPECT_VECS:
        print("vector count expected %d" % EXPECT_VECS[n], flush=True)
    if n in (4, 5):
        ref = load(os.path.join("reference_E", "E_orig_n%d.sobj" % n))
        bad = [k for k in ref.keys() if new.get(k) != ref[k]] + [k for k in new.keys() if k not in ref]
        t_ref = json.load(open(os.path.join("reference_E", "E_orig_n%d.json" % n)))["seconds"]
        print("original function: %.1f s (+ short vectors and dictionary);  v2 speed-up on the function alone: %.0fx" % (t_ref, t_ref / t1), flush=True)
        print("compared with the saved output of the original: %d mismatching keys -> %s" % (len(bad), "IDENTICAL" if not bad else "DIFFERENT"), flush=True)
    if n == 6:
        bad = []
        for k, v in new.items():
            exp = NB6.get(k, ['0', '0', '0', '0'])
            if [str(z) for z in v] != exp: bad.append(k)
        print("compared with the n=6 output of the author's notebook: %d mismatching keys -> %s" % (len(bad), "IDENTICAL" if not bad else "DIFFERENT"), flush=True)
        for k in bad: print("   MISMATCH", k, [str(z) for z in new[k]], flush=True)
    for k in sorted(new.keys()):
        if any(z != 0 for z in new[k]): print("   nonzero:", k, flush=True)
    del new
