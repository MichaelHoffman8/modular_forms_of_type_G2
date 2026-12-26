# test_E_v3.sage -- checks G2_FC_dict_E_v3 (several processes) and times it.
# Needs: g2_motives_copy.sage with the E_v1, E_v2 and E_v3 blocks pasted at the end (in that order),
#        the NEW g2_enum.pyx in this folder, reference_E/E_orig_n4.sobj and E_orig_n5.sobj.
# Run:   caffeinate -dims sage test_E_v3.sage
import time, os, json, resource, sys
NPROC = 10
N_LIST = [4, 5, 6, 7]       # add 8 when you are happy with the timings
M_LIST = [1, 3, 5, 7]
load("g2_enum.pyx")
load("g2_motives_copy.sage")
X1_E, Y1_E = list_to_oct_pair_E([1, 1, -1], [], [-2, 1], Xoct, Yoct)
def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (r / 1e9) if sys.platform == "darwin" else (r / 1e6)
NB6 = {(0, -3, -1): ['0', '0', '379277575801425/256*t - 17240402788875/32', '17773555078772510535/32768*t + 508869875032264820655/65536'],
       (0, -3, 1): ['0', '0', '-379277575801425/256*t + 17240402788875/32', '-17773555078772510535/32768*t - 508869875032264820655/65536'],
       (1, -2, -1): ['0', '0', '-54182510828775/256*t + 2462914684125/32', '846359765655833835/32768*t + 24231898811060229555/65536']}
results = {}
for n in N_LIST:
    n = int(n)
    print("---- n = %d ----" % n, flush=True)
    t0 = time.perf_counter()
    new = G2_FC_dict_E_v3(X1_E, Y1_E, n, M_LIST, nproc=NPROC, timing=True)
    t1 = time.perf_counter() - t0
    print("v3 total: %.2f s,  parent process peak memory %.2f GB" % (t1, rss_gb()), flush=True)
    results[n] = {k: [str(z) for z in v] for k, v in new.items()}
    if n in (4, 5):
        ref = load(os.path.join("reference_E", "E_orig_n%d.sobj" % n))
        bad = [k for k in ref.keys() if new.get(k) != ref[k]] + [k for k in new.keys() if k not in ref]
        print("compared with the saved output of the original: %d mismatching keys -> %s" % (len(bad), "IDENTICAL" if not bad else "DIFFERENT"), flush=True)
    if n == 6:
        bad = [k for k, v in results[6].items() if v != NB6.get(k, ['0', '0', '0', '0'])]
        print("compared with the n=6 output of the author's notebook: %d mismatching keys -> %s" % (len(bad), "IDENTICAL" if not bad else "DIFFERENT"), flush=True)
    if n > 6 and 6 in results:
        bad = [k for k in results[6] if results[n].get(k) != results[6][k]]
        print("keys that already existed at n=6 keep their value: %d changed -> %s" % (len(bad), "OK" if not bad else "PROBLEM"), flush=True)
    for k in sorted(new.keys()):
        if any(z != 0 for z in new[k]): print("   nonzero:", k, flush=True)
    if n >= 7:
        json.dump({str(k): v for k, v in results[n].items()}, open(os.path.join("reference_E", "E_v3_n%d.json" % n), "w"), indent=1)
    del new
