# gl2_canon.sage
# ---------------------------------------------------------------------------
# Compare lists of binary cubic forms up to GL_2(Z) (determinant +-1, so f ~ -f).
#
# Form (a,b,c,d)  <->  f(x,y) = a x^3 + b x^2 y + c x y^2 + d y^3.
# Monic forms from v6 are (1,b,c,d).
#
# Usage in Sage:
#     load("gl2_canon.sage")
#     GL2_canon((1,0,-2,1))                      # canonical representative of the orbit
#     res = GL2_compare(listA, listB)            # each list may contain  (b,c,d)  or  (a,b,c,d)  or
#                                                #   (label, [a,b,c,d])  (label, [b,c,d])   -- mixed is fine
#     res["common"], res["only_A"], res["only_B"], res["skipped"]
#     GL2_compare_files("results_m2/results_n14.json", "labelled_list.txt", outdir="cubic_compare")
# Forms with discriminant <= 0 are skipped (and reported).  Labels (e.g. the numbers in your list) are carried
# along and shown next to the forms in the output.
#
# Method (valid for discriminant > 0): the Hessian
#     H = (b^2-3ac) x^2 + (bc-9ad) xy + (c^2-3bd) y^2
# is positive definite, and H(f o g) = det(g)^2 H(f) o g.  Gauss-reduce H (apply the same substitution
# to f), make the middle coefficient >= 0 (y -> -y), so H = (A,B,C) with 0 <= B <= A <= C, which is unique
# for the class.  The remaining freedom is the finite automorphism group of H; apply each element to f and
# keep the smallest form.  Two forms are GL_2(Z)-equivalent  <=>  their canonical forms are equal.
# Only integer arithmetic is used.  The code is plain Python (no ^ operator), so it also runs without Sage.
# ---------------------------------------------------------------------------
import os, re, csv, json, ast, collections
from itertools import product as _product

def GL2_disc(f):
    a, b, c, d = [int(t) for t in f]
    return b*b*c*c - 4*a*c**3 - 4*b**3*d - 27*a*a*d*d + 18*a*b*c*d

def GL2_sub(f, M):
    """f(p x + q y, r x + s y) for M = (p,q,r,s); returns (a',b',c',d')."""
    a, b, c, d = [int(t) for t in f]
    p, q, r, s = [int(t) for t in M]
    def mul(u, v):
        w = {}
        for (i1, j1), c1 in u.items():
            for (i2, j2), c2 in v.items():
                k = (i1 + i2, j1 + j2)
                w[k] = w.get(k, 0) + c1*c2
        return w
    X = {(1, 0): p, (0, 1): q}
    Y = {(1, 0): r, (0, 1): s}
    X2 = mul(X, X); X3 = mul(X2, X)
    Y2 = mul(Y, Y); Y3 = mul(Y2, Y)
    XY = mul(X2, Y); XY2 = mul(X, Y2)
    out = {}
    for coef, poly in ((a, X3), (b, XY), (c, XY2), (d, Y3)):
        for k, v in poly.items():
            out[k] = out.get(k, 0) + coef*v
    return (out.get((3, 0), 0), out.get((2, 1), 0), out.get((1, 2), 0), out.get((0, 3), 0))

def _GL2_hessian(f):
    a, b, c, d = f
    return (b*b - 3*a*c, b*c - 9*a*d, c*c - 3*b*d)

def _GL2_qsub(q, M):
    A, B, C = q
    p, qq, r, s = M
    return (A*p*p + B*p*r + C*r*r,
            2*A*p*qq + B*(p*s + qq*r) + 2*C*r*s,
            A*qq*qq + B*qq*s + C*s*s)

def _GL2_compose(M, N):
    p, q, r, s = M; P, Q, R, S = N
    return (p*P + q*R, p*Q + q*S, r*P + s*R, r*Q + s*S)

def _GL2_reduce(f):
    """(f o g, H o g) with H o g = (A,B,C), 0 <= B <= A <= C."""
    f = tuple(int(t) for t in f)
    if GL2_disc(f) <= 0:
        raise ValueError("discriminant %d <= 0: not supported" % GL2_disc(f))
    g = (1, 0, 0, 1)
    q = _GL2_hessian(f)
    while True:
        A, B, C = q
        if A > C:
            step = (0, 1, 1, 0)                       # swap x, y
        elif abs(B) > A:
            k = (B + A) // (2*A)                      # nearest integer to B/(2A)
            step = (1, -k, 0, 1)                      # x -> x - k y
        elif B < 0:
            step = (1, 0, 0, -1)                      # y -> -y
        else:
            break
        g = _GL2_compose(g, step)
        q = _GL2_qsub(q, step)
    return GL2_sub(f, g), q

_GL2_AUT = [M for M in _product((-1, 0, 1), repeat=4) if abs(M[0]*M[3] - M[1]*M[2]) == 1]

def _GL2_key(t):
    return (t[0] <= 0, t)      # among the automorphic images prefer a > 0, then lexicographically smallest

def GL2_canon(f):
    """Canonical GL_2(Z)-representative (a,b,c,d) of the cubic f (needs disc > 0)."""
    if len(f) == 3:
        f = (1,) + tuple(f)
    fr, q = _GL2_reduce(f)
    best = None
    for M in _GL2_AUT:
        if _GL2_qsub(q, M) == q:
            t = GL2_sub(fr, M)
            if best is None or _GL2_key(t) < _GL2_key(best):
                best = t
    return best

def GL2_equivalent(f, g):
    return GL2_disc(f if len(f) == 4 else (1,) + tuple(f)) == GL2_disc(g if len(g) == 4 else (1,) + tuple(g)) and GL2_canon(f) == GL2_canon(g)

def _GL2_item(x):
    """(label, form).  Accepts (a,b,c,d), (b,c,d), (label,[a,b,c,d]), (label,[b,c,d])."""
    x = tuple(x)
    if len(x) == 2 and isinstance(x[1], (list, tuple)):
        label, f = x[0], tuple(int(t) for t in x[1])
    else:
        label, f = None, tuple(int(t) for t in x)
    if len(f) == 3: f = (1,) + f
    return label, f

def GL2_orbits(items):
    """({canonical form: [(form, label), ...]}, skipped) ;  forms with disc <= 0 or wrong length are skipped."""
    orb = collections.defaultdict(list); skipped = []
    for x in items:
        label, f = _GL2_item(x)
        if len(f) != 4:
            skipped.append((f, label, "need 3 or 4 coefficients")); continue
        D = GL2_disc(f)
        if D <= 0:
            skipped.append((f, label, "disc %d <= 0 (skipped)" % D)); continue
        orb[GL2_canon(f)].append((f, label))
    return dict(orb), skipped

def GL2_compare(A, B):
    """Compare two lists up to GL_2(Z).  Entries as in _GL2_item.  Returns a dict:
       common  : [(canonical form, [(form,label) from A], [(form,label) from B]), ...]
       only_A, only_B : [(canonical form, [(form,label)]), ...]
       skipped : [("A" or "B", form, label, reason), ...]
       orbits_A, orbits_B : {canonical form: [(form,label)]}"""
    oa, sa = GL2_orbits(A); ob, sb = GL2_orbits(B)
    srt = lambda S: sorted(S, key=lambda c: (GL2_disc(c), c))
    return {"orbits_A": oa, "orbits_B": ob,
            "common": [(c, oa[c], ob[c]) for c in srt(set(oa) & set(ob))],
            "only_A": [(c, oa[c]) for c in srt(set(oa) - set(ob))],
            "only_B": [(c, ob[c]) for c in srt(set(ob) - set(oa))],
            "skipped": [("A",) + s for s in sa] + [("B",) + s for s in sb]}

def GL2_read_forms(path, order="abcd", m=2):
    """Read a list of cubics from a file.  Supported:
       * a results_n*.json file of run_all_m2.sage  (label = the Fourier coefficient, for m = m)
       * a Python/Sage list literal, e.g.  [(7,[1,0,-7,-7]), (9,[1,0,-3,-1]), ...]   ('#' comment lines are ignored)
       * plain text, one form per line (all integers on the line are read; 3 numbers = monic b c d)
       order='dcba' reverses the coefficient order of plain-text lines / of the lists."""
    if path.endswith(".json"):
        return [(r.get("v6") or r.get("orig"), (1, r["b"], r["c"], r["d"]))
                for r in json.load(open(path))["rows"] if r["m"] == int(m)]
    text = "\n".join(l for l in open(path) if not l.strip().startswith("#"))
    try:
        data = ast.literal_eval(text.strip())
        items = []
        for x in data:
            label, f = _GL2_item(x)
            if order == "dcba": f = f[::-1] if len(x) != 2 or not isinstance(x[1], (list, tuple)) else f[::-1]
            items.append((label, f))
        return items
    except Exception:
        pass
    items = []
    for line in text.splitlines():
        nums = [int(t) for t in re.findall(r"-?\d+", line)]
        if not nums: continue
        if order == "dcba": nums = nums[::-1]
        items.append((None, tuple(nums)))
    return items

def _GL2_fmt(lst):
    """[(form,label),...] -> "(1,0,-7,-7) [7,21,28]; (1,0,-7,7) [..]" (labels shown if present)."""
    d = collections.OrderedDict()
    for f, lab in sorted(lst, key=lambda t: t[0]):
        d.setdefault(f, [])
        if lab is not None: d[f].append(str(lab))
    return "; ".join("(%d,%d,%d,%d)" % f + (" [" + ",".join(l) + "]" if l else "") for f, l in d.items())

def GL2_compare_files(fileA, fileB, outdir="cubic_compare", orderA="abcd", orderB="abcd", m=2):
    """Read two lists, compare up to GL_2(Z), write common.csv / only_A.csv / only_B.csv / skipped.csv / summary.txt.
       Labels of A and B (for a v6 json: the Fourier coefficient; for your list: the number) are shown in brackets."""
    A = GL2_read_forms(fileA, orderA, m); B = GL2_read_forms(fileB, orderB, m)
    res = GL2_compare(A, B)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "common.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["canonical (a,b,c,d)", "disc", "forms in A [labels]", "forms in B [labels]"])
        for c, la, lb in res["common"]:
            w.writerow(["(%d,%d,%d,%d)" % c, GL2_disc(c), _GL2_fmt(la), _GL2_fmt(lb)])
    for name, key in (("only_A.csv", "only_A"), ("only_B.csv", "only_B")):
        with open(os.path.join(outdir, name), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["canonical (a,b,c,d)", "disc", "forms [labels]"])
            for c, l in res[key]: w.writerow(["(%d,%d,%d,%d)" % c, GL2_disc(c), _GL2_fmt(l)])
    with open(os.path.join(outdir, "skipped.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["list", "form", "label", "reason"])
        for s in res["skipped"]: w.writerow([s[0], "(%s)" % ",".join(str(t) for t in s[1]), s[2], s[3]])
    nsk = collections.Counter(s[0] for s in res["skipped"])
    txt = ["A: %s  (%d entries, %d skipped -> %d GL2(Z)-orbits)" % (fileA, len(A), nsk["A"], len(res["orbits_A"])),
           "B: %s  (%d entries, %d skipped -> %d GL2(Z)-orbits)" % (fileB, len(B), nsk["B"], len(res["orbits_B"])),
           "common orbits: %d   only in A: %d   only in B: %d" % (len(res["common"]), len(res["only_A"]), len(res["only_B"]))]
    open(os.path.join(outdir, "summary.txt"), "w").write("\n".join(txt) + "\n")
    print("\n".join(txt)); print("files written to " + outdir + "/")
    return res
