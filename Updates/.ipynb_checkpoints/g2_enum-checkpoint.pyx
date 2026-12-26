# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False, language_level=3
# distutils: extra_compile_args = -O3
"""
g2_enum.pyx -- streaming Fincke-Pohst enumeration of all integer vectors y with  y^T (Mr/2) y <= T
for an (LLL-reduced) integral Gram matrix Mr.  Vectors are returned in blocks, so no big list is ever stored.

    e = G2Enum(Mr, T)            # Mr: 2-d int64 numpy array (the matrix of the quadratic form Q(y)=y^T Mr y / 2)
    buf = np.empty((100000, N), dtype=np.int32)
    while True:
        k = e.fill(buf)           # number of rows written (0 = finished)
        if k == 0: break
        ... use buf[:k] ...

Every vector (both signs) is produced exactly once.  The caller must recheck the exact integer value of Q
(the float bound T is only used for pruning).
"""
import numpy as np
from libc.math cimport sqrt, floor, ceil
from libc.stdint cimport int32_t

cdef class G2Enum:
    cdef int n
    cdef double[:, ::1] mu
    cdef double[::1] r
    cdef double[:, ::1] sg
    cdef double[::1] ctr, rem
    cdef int32_t[::1] y, hi
    cdef int lev
    cdef bint finished
    cdef long long nodes

    def __init__(self, Mr, double T, prefix=None):
        """prefix: optional list [y_{n-1}, y_{n-2}, ..., y_{n-k}] of fixed top coordinates (for splitting the work)."""
        A = np.asarray(Mr, dtype=np.float64) / 2.0
        cdef int n = A.shape[0]
        self.n = n
        R = np.linalg.cholesky(A).T                    # A = R^T R,  R upper triangular
        d = np.diag(R).copy()
        self.r = (d * d)
        mu = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                mu[i, j] = R[i, j] / d[i]
        self.mu = mu
        self.sg = np.zeros((n + 1, n))
        self.ctr = np.zeros(n)
        self.rem = np.zeros(n)
        self.y = np.zeros(n, dtype=np.int32)
        self.hi = np.zeros(n, dtype=np.int32)
        self.finished = False
        self.nodes = 0
        self._floor = 0
        # level n-1
        self.ctr[n - 1] = 0.0
        self.rem[n - 1] = T
        self.lev = n - 1
        self._start_level(n - 1)
        if prefix is not None:
            self._set_prefix(list(prefix))

    cdef void _start_level(self, int L):
        cdef double rad = sqrt(self.rem[L] / self.r[L]) if self.rem[L] > 0 else 0.0
        cdef double c = self.ctr[L]
        cdef double lo = ceil(c - rad - 1e-9)
        self.y[L] = <int32_t>lo - 1
        self.hi[L] = <int32_t>floor(c + rad + 1e-9)

    def _set_prefix(self, list pre):
        # fix y[n-1], y[n-2], ... to the given values; the enumeration then covers only that subtree
        cdef int n = self.n
        cdef int k, L, i
        cdef double dlt, remL
        for k in range(len(pre)):
            i = n - 1 - k
            v = pre[k]
            if v < self.y[i] + 1 or v > self.hi[i]:
                self.finished = True; return
            self.y[i] = v
            for L in range(i):
                self.sg[i, L] = self.sg[i + 1, L] + self.mu[L, i] * v
            L = i - 1
            dlt = v - self.ctr[i]
            remL = self.rem[i] - self.r[i] * dlt * dlt
            if remL < 0: remL = 0
            self.rem[L] = remL
            self.ctr[L] = -self.sg[i, L]
            self._start_level(L)
            self.lev = L
        self._floor = n - len(pre)      # lowest level index that may not be exceeded when ascending

    cdef int _floor

    def fill(self, int32_t[:, ::1] out):
        cdef int cap = out.shape[0]
        cdef int n = self.n
        cdef int nrows = 0
        cdef int i = self.lev
        cdef int k, L, top = n
        cdef double dlt, remL
        cdef int stop = self._floor if self._floor > 0 else n
        if self.finished:
            return 0
        while True:
            self.y[i] += 1
            if self.y[i] > self.hi[i]:
                i += 1
                if i >= stop:
                    self.finished = True
                    break
                continue
            for k in range(i):
                self.sg[i, k] = self.sg[i + 1, k] + self.mu[k, i] * self.y[i]
            if i == 0:
                for k in range(n):
                    out[nrows, k] = self.y[k]
                nrows += 1
                if nrows == cap:
                    break
                continue
            L = i - 1
            dlt = self.y[i] - self.ctr[i]
            remL = self.rem[i] - self.r[i] * dlt * dlt
            if remL < 0: remL = 0
            self.rem[L] = remL
            self.ctr[L] = -self.sg[i, L]
            self._start_level(L)
            i = L
        self.lev = i
        return nrows

    def prefixes(self, int k):
        """List all admissible values (y[n-1], y[n-2], ..., y[n-k]) of the top k coordinates, in enumeration order.
        Use on a fresh enumerator created WITHOUT prefix.  The union of the subtrees below these prefixes is the whole set."""
        cdef int n = self.n
        cdef int i = n - 1
        cdef int j, L
        cdef double dlt, remL
        cdef list res = []
        while True:
            self.y[i] += 1
            if self.y[i] > self.hi[i]:
                i += 1
                if i >= n:
                    break
                continue
            for j in range(i):
                self.sg[i, j] = self.sg[i + 1, j] + self.mu[j, i] * self.y[i]
            if i == n - k:
                res.append(tuple([int(self.y[n - 1 - t]) for t in range(k)]))
                continue
            L = i - 1
            dlt = self.y[i] - self.ctr[i]
            remL = self.rem[i] - self.r[i] * dlt * dlt
            if remL < 0: remL = 0
            self.rem[L] = remL
            self.ctr[L] = -self.sg[i, L]
            self._start_level(L)
            i = L
        return res
