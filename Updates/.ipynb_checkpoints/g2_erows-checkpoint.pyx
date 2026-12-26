# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False, language_level=3
# distutils: extra_compile_args = -O3
"""
g2_erows.pyx -- compiled row kernel for G2_FC_dict_E.

For a block W (N x 27, int32) of lattice vectors it computes, for every row, the integer key (B,C,D) and, if the key
is one of the wanted keys, the Gaussian integer val' = dX*dY*val, and adds val'^m (exactly, in 128-bit integers) to the
per-key sums.  Exactly the arithmetic of _E_chunk (numpy version), written as one C loop.

    k = ERows(consts...)      # see make_erows() in the sage snippet
    k.run(W)                  # W: int32 array (N, 27)
    k.result()                # {(b,c,d): {m: [re, im]}}   python integers
Requirements: dB = dC = dT = 1; max exponent <= 7; |val'| components < 2^15 (otherwise OverflowError).
"""
import numpy as np
from libc.stdint cimport int32_t
from libc.stdlib cimport calloc, free

cdef extern from *:
    """
    #include <stdint.h>
    #include <string.h>
    typedef __int128 i128_t;

    static inline int dot8(const int32_t* a, const int32_t* b){
        int s = 0; for (int i = 0; i < 8; i++) s += a[i] * b[i]; return s; }
    static inline int bil8(const int32_t* a, const int32_t* M, const int32_t* b){
        int32_t t[8] = {0,0,0,0,0,0,0,0};
        for (int i = 0; i < 8; i++){ const int32_t ai = a[i]; const int32_t* Mi = M + 8*i;
            for (int j = 0; j < 8; j++) t[j] += ai * Mi[j]; }
        int s = 0; for (int j = 0; j < 8; j++) s += t[j] * b[j];
        return s; }
    static inline int quad8(const int32_t* Q, const int32_t* x){ return bil8(x, Q, x); }

    static long long i128_hi(const i128_t* p, long k){ return (long long)(p[k] >> 64); }
    static unsigned long long i128_lo(const i128_t* p, long k){ return (unsigned long long)p[k]; }
    static void i128_zero(i128_t* p, long n){ memset(p, 0, n * sizeof(i128_t)); }

    /* returns 0 = ok, 1 = overflow guard, 2 = odd quadratic value */
    static int erows_run(const int32_t* W, long N,
        const int32_t* Qm, const int32_t* pB, const int32_t* bsp, const int32_t* bp, const int32_t* Mb,
        const int32_t* Tdense,
        const int32_t* Pre, const int32_t* Pim, const int32_t* Sre, const int32_t* Sim,
        const int32_t* Qre, const int32_t* Qim, const int32_t* Mre, const int32_t* Mim,
        const int32_t* table, int Cr, int Dr, int maxm, const int* mslot, int nm,
        i128_t* acc_re, i128_t* acc_im, long* nhit)
    {
        long hits = 0;
        const int LIM = 32768;
        for (long r = 0; r < N; r++){
            const int32_t* w = W + 27 * r;
            const int32_t c1 = w[0], c2 = w[1], c3 = w[2];
            const int32_t* x1 = w + 3; const int32_t* v2 = w + 11; const int32_t* v3 = w + 19;
            int B = 0;
            for (int i = 0; i < 11; i++) B += pB[i] * w[i];
            for (int i = 0; i < 8; i++) B += bsp[i] * (v2[i] + v3[i]);
            if (B < 0 || B > 1) continue;
            int q1 = quad8(Qm, x1), q2 = quad8(Qm, v2), q3 = quad8(Qm, v3);
            if ((q1 | q2 | q3) & 1) return 2;
            int nx1 = q1 / 2, nx2 = q2 / 2, nx3 = q3 / 2;
            int C = 2 * (c1*c2 + c2*c3 + c3*c1 - nx1) - 2 * (nx2 + nx3)
                  - c1 * dot8(bp, x1) - c2 * dot8(bp, v2) - c3 * dot8(bp, v3)
                  + bil8(v3, Mb, x1) + bil8(x1, Mb, v2) + bil8(v2, Mb, v3);
            if (C < -Cr || C > Cr) continue;
            int32_t Mx[64];
            for (int j = 0; j < 64; j++) Mx[j] = 0;
            for (int k = 0; k < 8; k++){ const int32_t xk = x1[k]; const int32_t* Tkp = Tdense + 64*k;
                for (int j = 0; j < 64; j++) Mx[j] += xk * Tkp[j]; }
            int D = c1 * (c2*c3 - nx1) - c2 * nx2 - c3 * nx3 + bil8(v2, Mx, v3);
            if (D < -Dr || D > Dr) continue;
            int id = table[((long)B * (2*Cr + 1) + (C + Cr)) * (2*Dr + 1) + (D + Dr)];
            if (id < 0) continue;
            /* the two sides X (s=0) and Y (s=1) */
            int P0 = c2*c3 - nx1, P1 = c1*c3 - nx2, P2 = c1*c2 - nx3;
            long long E_re[2], E_im[2], T_re[2], T_im[2];
            for (int s = 0; s < 2; s++){
                const int32_t* pr = Pre + 27*s; const int32_t* pi = Pim + 27*s;
                int er = 0, ei = 0;
                for (int i = 0; i < 27; i++){ er += pr[i] * w[i]; ei += pi[i] * w[i]; }
                const int32_t* sr = Sre + 3*s; const int32_t* si = Sim + 3*s;
                const int32_t* qr = Qre + 24*s; const int32_t* qi = Qim + 24*s;
                const int32_t* mr = Mre + 192*s; const int32_t* mi = Mim + 192*s;
                int tr = sr[0]*P0 + sr[1]*P1 + sr[2]*P2 - c1*dot8(qr, x1) - c2*dot8(qr + 8, v2) - c3*dot8(qr + 16, v3)
                       + bil8(v2, mr, v3) + bil8(v3, mr + 64, x1) + bil8(x1, mr + 128, v2);
                int ti = si[0]*P0 + si[1]*P1 + si[2]*P2 - c1*dot8(qi, x1) - c2*dot8(qi + 8, v2) - c3*dot8(qi + 16, v3)
                       + bil8(v2, mi, v3) + bil8(v3, mi + 64, x1) + bil8(x1, mi + 128, v2);
                E_re[s] = er; E_im[s] = ei; T_re[s] = tr; T_im[s] = ti;
            }
            long long vre = E_re[0]*T_re[1] - E_im[0]*T_im[1] - (E_re[1]*T_re[0] - E_im[1]*T_im[0]);
            long long vim = E_re[0]*T_im[1] + E_im[0]*T_re[1] - (E_re[1]*T_im[0] + E_im[1]*T_re[0]);
            if (vre >= LIM || vre <= -LIM || vim >= LIM || vim <= -LIM) return 1;
            i128_t pr_ = vre, pi_ = vim;
            for (int e = 1; e <= maxm; e++){
                int sl = mslot[e];
                if (sl >= 0){ acc_re[(long)id * nm + sl] += pr_; acc_im[(long)id * nm + sl] += pi_; }
                if (e < maxm){
                    i128_t nr = pr_ * vre - pi_ * vim;
                    i128_t ni = pr_ * vim + pi_ * vre;
                    pr_ = nr; pi_ = ni;
                }
            }
            hits++;
        }
        *nhit += hits;
        return 0;
    }
    """
    ctypedef int i128_t "i128_t"
    int erows_run(const int32_t* W, long N, const int32_t* Qm, const int32_t* pB, const int32_t* bsp, const int32_t* bp, const int32_t* Mb,
                  const int32_t* Tdense,
                  const int32_t* Pre, const int32_t* Pim, const int32_t* Sre, const int32_t* Sim,
                  const int32_t* Qre, const int32_t* Qim, const int32_t* Mre, const int32_t* Mim,
                  const int32_t* table, int Cr, int Dr, int maxm, const int* mslot, int nm,
                  i128_t* acc_re, i128_t* acc_im, long* nhit) nogil
    long long i128_hi(const i128_t* p, long k)
    unsigned long long i128_lo(const i128_t* p, long k)
    void i128_zero(i128_t* p, long n)

cdef i32(a):
    return np.ascontiguousarray(a, dtype=np.int32).reshape(-1)

cdef class ERows:
    cdef int32_t[::1] Qm, pB, bsp, bp, Mb, Tdense, Pre, Pim, Sre, Sim, Qre, Qim, Mre, Mim
    cdef int32_t[::1] table
    cdef int[::1] mslot
    cdef int Cr, Dr, maxm, nm, nkeys
    cdef i128_t* acc_re
    cdef i128_t* acc_im
    cdef long nhit
    cdef list keys, mlist
    cdef dict total

    def __init__(self, Q, pB, bsp, bp, Mb, T, X, Y, keys, m_list):
        """Q (8,8), pB (11), bsp (8), bp (8), Mb (8,8), T (8,8,8) int arrays (unscaled: dB=dC=dT=1);
           X, Y: dicts with 's': (re3,im3), 'p': (re27,im27), 'q': [(re8,im8)]*3, 'M': [(re88,im88)]*3;
           keys: list of wanted (b,c,d); m_list: exponents (each <= 7)."""
        self.mlist = [int(m) for m in m_list]
        self.maxm = max(self.mlist)
        if self.maxm > 7 or min(self.mlist) < 1:
            raise ValueError("exponents must be between 1 and 7")
        self.Qm = i32(Q); self.pB = i32(pB); self.bsp = i32(bsp); self.bp = i32(bp); self.Mb = i32(Mb)
        self.Tdense = i32(np.asarray(T))                 # T[k][i][j] flattened: 64*k + 8*i + j
        S = [X, Y]
        self.Pre = i32(np.concatenate([s['p'][0] for s in S])); self.Pim = i32(np.concatenate([s['p'][1] for s in S]))
        self.Sre = i32(np.concatenate([s['s'][0] for s in S])); self.Sim = i32(np.concatenate([s['s'][1] for s in S]))
        self.Qre = i32(np.concatenate([np.asarray(q[0]).reshape(-1) for s in S for q in s['q']]))
        self.Qim = i32(np.concatenate([np.asarray(q[1]).reshape(-1) for s in S for q in s['q']]))
        self.Mre = i32(np.concatenate([np.asarray(m[0]).reshape(-1) for s in S for m in s['M']]))
        self.Mim = i32(np.concatenate([np.asarray(m[1]).reshape(-1) for s in S for m in s['M']]))
        # key table: index ((b*(2Cr+1) + c+Cr)*(2Dr+1) + d+Dr)
        self.keys = [tuple(int(z) for z in k) for k in keys]
        self.Cr = max(abs(k[1]) for k in self.keys); self.Dr = max(abs(k[2]) for k in self.keys)
        tab = -np.ones(2 * (2 * self.Cr + 1) * (2 * self.Dr + 1), dtype=np.int32)
        for idx, (b, c, d) in enumerate(self.keys):
            if b not in (0, 1): raise ValueError("keys must have b in {0,1}")
            tab[(b * (2 * self.Cr + 1) + (c + self.Cr)) * (2 * self.Dr + 1) + (d + self.Dr)] = idx
        self.table = tab
        ms = -np.ones(16, dtype=np.int32)
        for sl, m in enumerate(self.mlist): ms[m] = sl
        self.mslot = ms
        self.nm = len(self.mlist); self.nkeys = len(self.keys)
        self.acc_re = <i128_t*>calloc(self.nkeys * self.nm, 16)
        self.acc_im = <i128_t*>calloc(self.nkeys * self.nm, 16)
        self.nhit = 0
        self.total = {}

    def __dealloc__(self):
        free(self.acc_re); free(self.acc_im)

    cdef void _flush(self):
        cdef long k
        cdef long n = self.nkeys * self.nm
        for k in range(n):
            re = (int(i128_hi(self.acc_re, k)) << 64) + int(i128_lo(self.acc_re, k))
            im = (int(i128_hi(self.acc_im, k)) << 64) + int(i128_lo(self.acc_im, k))
            if re != 0 or im != 0:
                e = self.total.setdefault(k, [0, 0]); e[0] += re; e[1] += im
        i128_zero(self.acc_re, n); i128_zero(self.acc_im, n)

    def run(self, int32_t[:, ::1] W):
        cdef long N = W.shape[0]
        cdef long start = 0, nb
        cdef int rc
        cdef long BLOCK = 1 << 19                       # 2^19 rows between flushes keeps the 128-bit sums exact
        while start < N:
            nb = BLOCK if N - start > BLOCK else N - start
            with nogil:
                rc = erows_run(&W[start, 0], nb, &self.Qm[0], &self.pB[0], &self.bsp[0], &self.bp[0], &self.Mb[0],
                               &self.Tdense[0],
                               &self.Pre[0], &self.Pim[0], &self.Sre[0], &self.Sim[0],
                               &self.Qre[0], &self.Qim[0], &self.Mre[0], &self.Mim[0],
                               &self.table[0], self.Cr, self.Dr, self.maxm, &self.mslot[0], self.nm,
                               self.acc_re, self.acc_im, &self.nhit)
            self._flush()
            if rc == 1:
                raise OverflowError("|val'| >= 2^15: the 128-bit kernel is not safe for this n")
            if rc == 2:
                raise ValueError("odd value of v*Q*v")
            start += nb

    def hits(self):
        return self.nhit

    def result(self):
        out = {}
        for k, (re, im) in self.total.items():
            key = self.keys[k // self.nm]; m = self.mlist[k % self.nm]
            out.setdefault(key, {})[m] = [re, im]
        for key, S in out.items():                    # every exponent must be present for a key that has any hit
            for m in self.mlist:
                S.setdefault(m, [0, 0])
        return out
