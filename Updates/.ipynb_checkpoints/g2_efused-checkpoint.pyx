# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False, language_level=3
# distutils: extra_compile_args = -O3
"""
g2_efused.pyx -- fused enumeration + row kernel for G2_FC_dict_E  (steps K2 + K3).

One C loop does: Fincke-Pohst enumeration of all lattice vectors v with Q(v) <= n (in LLL-reduced coordinates y),
the coordinates x = y*Tmap (maintained incrementally), the key (B,C,D), val' and the exact 128-bit sums of val'^m.

half=True  (K3):  only one vector of each pair {v,-v} is enumerated (first nonzero y from the top is positive) and the
symmetry B(-v) = -B(v), C(-v) = C(v), D(-v) = -D(v), val'(-v) = -val'(v) is used:
      B = 1  : key (1,C,D),   +val'            B = -1 : key (1,C,-D), -val'
      B = 0  : key (0,C,D) with +val'  and  key (0,C,-D) with -val'          (B = 0 vectors give two contributions)
half=False: all vectors are enumerated and every vector contributes to its own key only.
"""
import numpy as np
from libc.stdint cimport int32_t
from libc.stdlib cimport calloc, free, malloc

cdef extern from *:
    """
    #include <stdint.h>
    #include <string.h>
    #include <math.h>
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

    typedef struct {
        /* enumeration */
        double mu[27*27], r[27], ctr[27], rem[27], sg[28*27];
        int32_t U[27*27];
        int32_t y[27], hi[27], xs[28*27];
        unsigned char zup[28];
        int lev, stop, finished, half;
        double T;
        long nleaf, nadds;
        /* rows */
        int32_t Qm[64], pB[11], bsp[8], bp[8], Mb[64], Tdense[512];
        int32_t Pre[54], Pim[54], Sre[6], Sim[6], Qre[48], Qim[48], Mre[384], Mim[384];
        int Cr, Dr, maxm, nm;
        int32_t mslot[16];
        const int32_t* table;
        i128_t* acc_re; i128_t* acc_im;
    } esn_t;

    static void esn_set_enum(esn_t* s, const double* mu, const double* r, const int32_t* U, double T, int half){
        memcpy(s->mu, mu, sizeof(s->mu)); memcpy(s->r, r, sizeof(s->r)); memcpy(s->U, U, sizeof(s->U));
        s->T = T; s->half = half; }
    static void esn_set_rows(esn_t* s, const int32_t* Qm, const int32_t* pB, const int32_t* bsp, const int32_t* bp,
        const int32_t* Mb, const int32_t* Td, const int32_t* Pre, const int32_t* Pim, const int32_t* Sre, const int32_t* Sim,
        const int32_t* Qre, const int32_t* Qim, const int32_t* Mre, const int32_t* Mim,
        const int32_t* table, int Cr, int Dr, int maxm, const int32_t* mslot, int nm, i128_t* acc_re, i128_t* acc_im){
        memcpy(s->Qm, Qm, sizeof(s->Qm)); memcpy(s->pB, pB, sizeof(s->pB)); memcpy(s->bsp, bsp, sizeof(s->bsp));
        memcpy(s->bp, bp, sizeof(s->bp)); memcpy(s->Mb, Mb, sizeof(s->Mb)); memcpy(s->Tdense, Td, sizeof(s->Tdense));
        memcpy(s->Pre, Pre, sizeof(s->Pre)); memcpy(s->Pim, Pim, sizeof(s->Pim));
        memcpy(s->Sre, Sre, sizeof(s->Sre)); memcpy(s->Sim, Sim, sizeof(s->Sim));
        memcpy(s->Qre, Qre, sizeof(s->Qre)); memcpy(s->Qim, Qim, sizeof(s->Qim));
        memcpy(s->Mre, Mre, sizeof(s->Mre)); memcpy(s->Mim, Mim, sizeof(s->Mim));
        s->table = table; s->Cr = Cr; s->Dr = Dr; s->maxm = maxm; s->nm = nm;
        memcpy(s->mslot, mslot, sizeof(s->mslot)); s->acc_re = acc_re; s->acc_im = acc_im; }

    static void start_level(esn_t* s, int L){
        double rad = s->rem[L] > 0 ? sqrt(s->rem[L] / s->r[L]) : 0.0;
        double c = s->ctr[L];
        double lo = ceil(c - rad - 1e-9);
        double hi = floor(c + rad + 1e-9);
        if (s->half && s->zup[L] && lo < 0) lo = 0;
        s->y[L] = (int32_t)lo - 1;
        s->hi[L] = (int32_t)hi;
    }
    static inline void node_set(esn_t* s, int i){
        const int32_t yi = s->y[i];
        for (int k = 0; k < i; k++) s->sg[i*27 + k] = s->sg[(i+1)*27 + k] + s->mu[k*27 + i] * yi;
        const int32_t* Ui = s->U + 27*i; const int32_t* xp = s->xs + (i+1)*27; int32_t* xo = s->xs + i*27;
        for (int k = 0; k < 27; k++) xo[k] = xp[k] + yi * Ui[k];
    }
    /* start a piece: pre = (y[26], y[25], ..., y[27-k]) fixed; k may be 0 */
    static void esn_start(esn_t* s, const int* pre, int k){
        const int n = 27;
        memset(s->sg, 0, sizeof(s->sg)); memset(s->xs, 0, sizeof(s->xs)); memset(s->y, 0, sizeof(s->y));
        s->finished = 0; s->nleaf = 0; s->nadds = 0;
        s->ctr[n-1] = 0.0; s->rem[n-1] = s->T; s->zup[n-1] = 1;
        start_level(s, n-1); s->lev = n-1; s->stop = n;
        for (int t = 0; t < k; t++){
            int i = n - 1 - t; int v = pre[t];
            if (v < s->y[i] + 1 || v > s->hi[i]){ s->finished = 1; return; }
            s->y[i] = v; node_set(s, i);
            int L = i - 1;
            double dlt = v - s->ctr[i]; double remL = s->rem[i] - s->r[i]*dlt*dlt; if (remL < 0) remL = 0;
            s->rem[L] = remL; s->ctr[L] = -s->sg[i*27 + L];
            s->zup[L] = s->zup[i] && (v == 0);
            start_level(s, L); s->lev = L;
        }
        s->stop = n - k;
    }
    static inline int lookup(const esn_t* s, int b, int C, int D){
        if (C < -s->Cr || C > s->Cr || D < -s->Dr || D > s->Dr) return -1;
        return s->table[((long)b * (2*s->Cr + 1) + (C + s->Cr)) * (2*s->Dr + 1) + (D + s->Dr)];
    }
    /* 0 = ok, 1 = overflow guard, 2 = odd quadratic value */
    static int row_process(esn_t* s, const int32_t* w){
        const int half = s->half;
        int B = 0;
        for (int i = 0; i < 11; i++) B += s->pB[i] * w[i];
        const int32_t* x1 = w + 3; const int32_t* v2 = w + 11; const int32_t* v3 = w + 19;
        for (int i = 0; i < 8; i++) B += s->bsp[i] * (v2[i] + v3[i]);
        int mode;
        if (B == 1) mode = 1; else if (B == 0) mode = 3; else if (half && B == -1) mode = 2; else return 0;
        const int32_t c1 = w[0], c2 = w[1], c3 = w[2];
        int q1 = quad8(s->Qm, x1), q2 = quad8(s->Qm, v2), q3 = quad8(s->Qm, v3);
        if ((q1 | q2 | q3) & 1) return 2;
        int nx1 = q1 / 2, nx2 = q2 / 2, nx3 = q3 / 2;
        int C = 2 * (c1*c2 + c2*c3 + c3*c1 - nx1) - 2 * (nx2 + nx3)
              - c1 * dot8(s->bp, x1) - c2 * dot8(s->bp, v2) - c3 * dot8(s->bp, v3)
              + bil8(v3, s->Mb, x1) + bil8(x1, s->Mb, v2) + bil8(v2, s->Mb, v3);
        if (C < -s->Cr || C > s->Cr) return 0;
        int32_t Mx[64];
        for (int j = 0; j < 64; j++) Mx[j] = 0;
        for (int k = 0; k < 8; k++){ const int32_t xk = x1[k]; const int32_t* Tkp = s->Tdense + 64*k;
            for (int j = 0; j < 64; j++) Mx[j] += xk * Tkp[j]; }
        int D = c1 * (c2*c3 - nx1) - c2 * nx2 - c3 * nx3 + bil8(v2, Mx, v3);
        int id1 = -1, id2 = -1; int neg1 = 0;
        if (mode == 1){ id1 = lookup(s, 1, C, D); }
        else if (mode == 2){ id1 = lookup(s, 1, C, -D); neg1 = 1; }
        else { id1 = lookup(s, 0, C, D); if (half) id2 = lookup(s, 0, C, -D); }
        if (id1 < 0 && id2 < 0) return 0;
        int P0 = c2*c3 - nx1, P1 = c1*c3 - nx2, P2 = c1*c2 - nx3;
        long long E_re[2], E_im[2], T_re[2], T_im[2];
        for (int sd = 0; sd < 2; sd++){
            const int32_t* pr = s->Pre + 27*sd; const int32_t* pi = s->Pim + 27*sd;
            int er = 0, ei = 0;
            for (int i = 0; i < 27; i++){ er += pr[i] * w[i]; ei += pi[i] * w[i]; }
            const int32_t* sr = s->Sre + 3*sd; const int32_t* si = s->Sim + 3*sd;
            const int32_t* qr = s->Qre + 24*sd; const int32_t* qi = s->Qim + 24*sd;
            const int32_t* mr = s->Mre + 192*sd; const int32_t* mi = s->Mim + 192*sd;
            int tr = sr[0]*P0 + sr[1]*P1 + sr[2]*P2 - c1*dot8(qr, x1) - c2*dot8(qr + 8, v2) - c3*dot8(qr + 16, v3)
                   + bil8(v2, mr, v3) + bil8(v3, mr + 64, x1) + bil8(x1, mr + 128, v2);
            int ti = si[0]*P0 + si[1]*P1 + si[2]*P2 - c1*dot8(qi, x1) - c2*dot8(qi + 8, v2) - c3*dot8(qi + 16, v3)
                   + bil8(v2, mi, v3) + bil8(v3, mi + 64, x1) + bil8(x1, mi + 128, v2);
            E_re[sd] = er; E_im[sd] = ei; T_re[sd] = tr; T_im[sd] = ti;
        }
        long long vre = E_re[0]*T_re[1] - E_im[0]*T_im[1] - (E_re[1]*T_re[0] - E_im[1]*T_im[0]);
        long long vim = E_re[0]*T_im[1] + E_im[0]*T_re[1] - (E_re[1]*T_im[0] + E_im[1]*T_re[0]);
        const long long LIM = 32768;
        if (vre >= LIM || vre <= -LIM || vim >= LIM || vim <= -LIM) return 1;
        i128_t pr_ = vre, pi_ = vim;
        for (int e = 1; e <= s->maxm; e++){
            int sl = s->mslot[e];
            if (sl >= 0){
                int odd = e & 1;
                if (id1 >= 0){
                    long k1 = (long)id1 * s->nm + sl;
                    if (neg1 && odd){ s->acc_re[k1] -= pr_; s->acc_im[k1] -= pi_; } else { s->acc_re[k1] += pr_; s->acc_im[k1] += pi_; }
                }
                if (id2 >= 0){
                    long k2 = (long)id2 * s->nm + sl;
                    if (odd){ s->acc_re[k2] -= pr_; s->acc_im[k2] -= pi_; } else { s->acc_re[k2] += pr_; s->acc_im[k2] += pi_; }
                }
            }
            if (e < s->maxm){
                i128_t nr = pr_ * vre - pi_ * vim;
                i128_t ni = pr_ * vim + pi_ * vre;
                pr_ = nr; pi_ = ni;
            }
        }
        s->nadds += (id1 >= 0) + (id2 >= 0);
        return 0;
    }
    /* run until maxadds contributions were added or the piece is finished: 0 = more work, 1 = finished, 2 = overflow, 3 = odd q */
    static int esn_step(esn_t* s, long maxadds){
        const int n = 27;
        int i = s->lev; const int stop = s->stop;
        if (s->finished) return 1;
        while (1){
            s->y[i] += 1;
            if (s->y[i] > s->hi[i]){
                i++;
                if (i >= stop){ s->finished = 1; s->lev = i; return 1; }
                continue;
            }
            node_set(s, i);
            if (i == 0){
                s->nleaf++;
                int rc = row_process(s, s->xs);
                if (rc){ s->lev = 0; return rc == 1 ? 2 : 3; }
                if (s->nadds >= maxadds){ s->lev = 0; return 0; }
                continue;
            }
            int L = i - 1;
            double dlt = s->y[i] - s->ctr[i]; double remL = s->rem[i] - s->r[i]*dlt*dlt; if (remL < 0) remL = 0;
            s->rem[L] = remL; s->ctr[L] = -s->sg[i*27 + L];
            s->zup[L] = s->zup[i] && (s->y[i] == 0);
            start_level(s, L); i = L;
        }
    }
    static long long i128_hi(const i128_t* p, long k){ return (long long)(p[k] >> 64); }
    static unsigned long long i128_lo(const i128_t* p, long k){ return (unsigned long long)p[k]; }
    static void i128_zero(i128_t* p, long n){ memset(p, 0, n * sizeof(i128_t)); }
    """
    ctypedef int i128_t "i128_t"
    ctypedef struct esn_t:
        long nleaf
        long nadds
    void esn_set_enum(esn_t* s, const double* mu, const double* r, const int32_t* U, double T, int half)
    void esn_set_rows(esn_t* s, const int32_t* Qm, const int32_t* pB, const int32_t* bsp, const int32_t* bp,
        const int32_t* Mb, const int32_t* Td, const int32_t* Pre, const int32_t* Pim, const int32_t* Sre, const int32_t* Sim,
        const int32_t* Qre, const int32_t* Qim, const int32_t* Mre, const int32_t* Mim,
        const int32_t* table, int Cr, int Dr, int maxm, const int32_t* mslot, int nm, i128_t* acc_re, i128_t* acc_im)
    void esn_start(esn_t* s, const int* pre, int k)
    int esn_step(esn_t* s, long maxadds) nogil
    long long i128_hi(const i128_t* p, long k)
    unsigned long long i128_lo(const i128_t* p, long k)
    void i128_zero(i128_t* p, long n)

cdef i32(a):
    return np.ascontiguousarray(a, dtype=np.int32).reshape(-1)

cdef class EFused:
    cdef esn_t* st
    cdef i128_t* acc_re
    cdef i128_t* acc_im
    cdef object table_arr, keep
    cdef list keys, mlist
    cdef dict total
    cdef int nkeys, nm
    cdef long nleaf_total, nadds_total

    def __init__(self, Mr, Tmap, double T, Q, pB, bsp, bp, Mb, Tt, X, Y, keys, m_list, bint half):
        Mr = np.asarray(Mr, dtype=np.float64); n = Mr.shape[0]
        if n != 27: raise ValueError("dimension must be 27")
        A = Mr / 2.0
        R = np.linalg.cholesky(A).T
        d = np.diag(R).copy()
        mu = np.zeros((27, 27))
        for i in range(27):
            for j in range(i + 1, 27):
                mu[i, j] = R[i, j] / d[i]
        mu = np.ascontiguousarray(mu); rr = np.ascontiguousarray(d * d)
        U = i32(np.asarray(Tmap))
        self.mlist = [int(m) for m in m_list]
        if max(self.mlist) > 7 or min(self.mlist) < 1:
            raise ValueError("exponents must be between 1 and 7")
        S = [X, Y]
        Pre = i32(np.concatenate([s['p'][0] for s in S])); Pim = i32(np.concatenate([s['p'][1] for s in S]))
        Sre = i32(np.concatenate([s['s'][0] for s in S])); Sim = i32(np.concatenate([s['s'][1] for s in S]))
        Qre = i32(np.concatenate([np.asarray(q[0]).reshape(-1) for s in S for q in s['q']]))
        Qim = i32(np.concatenate([np.asarray(q[1]).reshape(-1) for s in S for q in s['q']]))
        Mre = i32(np.concatenate([np.asarray(m[0]).reshape(-1) for s in S for m in s['M']]))
        Mim = i32(np.concatenate([np.asarray(m[1]).reshape(-1) for s in S for m in s['M']]))
        self.keys = [tuple(int(z) for z in k) for k in keys]
        Cr = max(abs(k[1]) for k in self.keys); Dr = max(abs(k[2]) for k in self.keys)
        tab = -np.ones(2 * (2 * Cr + 1) * (2 * Dr + 1), dtype=np.int32)
        for idx, (b, c, dd) in enumerate(self.keys):
            if b not in (0, 1): raise ValueError("keys must have b in {0,1}")
            tab[(b * (2 * Cr + 1) + (c + Cr)) * (2 * Dr + 1) + (dd + Dr)] = idx
        ms = -np.ones(16, dtype=np.int32)
        for sl, m in enumerate(self.mlist): ms[m] = sl
        self.nm = len(self.mlist); self.nkeys = len(self.keys)
        self.acc_re = <i128_t*>calloc(self.nkeys * self.nm, 16)
        self.acc_im = <i128_t*>calloc(self.nkeys * self.nm, 16)
        self.st = <esn_t*>malloc(sizeof(esn_t) + 64)
        self.table_arr = tab
        arrs = [mu.reshape(-1), rr, U, i32(Q), i32(pB), i32(bsp), i32(bp), i32(Mb), i32(Tt), Pre, Pim, Sre, Sim, Qre, Qim, Mre, Mim, tab, ms]
        self.keep = arrs
        cdef double[::1] mu_v = arrs[0]
        cdef double[::1] r_v = arrs[1]
        cdef int32_t[::1] U_v = arrs[2], Q_v = arrs[3], pB_v = arrs[4], bsp_v = arrs[5], bp_v = arrs[6], Mb_v = arrs[7], T_v = arrs[8]
        cdef int32_t[::1] Pre_v = arrs[9], Pim_v = arrs[10], Sre_v = arrs[11], Sim_v = arrs[12]
        cdef int32_t[::1] Qre_v = arrs[13], Qim_v = arrs[14], Mre_v = arrs[15], Mim_v = arrs[16], tab_v = arrs[17], ms_v = arrs[18]
        esn_set_enum(self.st, &mu_v[0], &r_v[0], &U_v[0], T, 1 if half else 0)
        esn_set_rows(self.st, &Q_v[0], &pB_v[0], &bsp_v[0], &bp_v[0], &Mb_v[0], &T_v[0], &Pre_v[0], &Pim_v[0], &Sre_v[0], &Sim_v[0],
                     &Qre_v[0], &Qim_v[0], &Mre_v[0], &Mim_v[0], &tab_v[0], Cr, Dr, max(self.mlist), &ms_v[0], self.nm, self.acc_re, self.acc_im)
        self.total = {}
        self.nleaf_total = 0; self.nadds_total = 0

    def __dealloc__(self):
        free(self.acc_re); free(self.acc_im); free(self.st)

    cdef void _flush(self):
        cdef long k
        cdef long n = self.nkeys * self.nm
        for k in range(n):
            re = (int(i128_hi(self.acc_re, k)) << 64) + int(i128_lo(self.acc_re, k))
            im = (int(i128_hi(self.acc_im, k)) << 64) + int(i128_lo(self.acc_im, k))
            if re != 0 or im != 0:
                e = self.total.setdefault(k, [0, 0]); e[0] += re; e[1] += im
        i128_zero(self.acc_re, n); i128_zero(self.acc_im, n)

    def run_piece(self, prefix=None):
        """enumerate (and process) the subtree below `prefix` = (y26, y25, ...), or everything if None; returns #leaves"""
        cdef int pre[27]
        cdef int k = 0
        cdef int rc
        cdef long ADDS = 1 << 19                         # contributions between flushes: the 128-bit sums stay exact
        if prefix is not None:
            k = len(prefix)
            for t in range(k): pre[t] = int(prefix[t])
        esn_start(self.st, pre, k)
        while True:
            with nogil:
                rc = esn_step(self.st, ADDS)
            self._flush()
            self.nadds_total += self.st.nadds
            self.st.nadds = 0
            if rc == 0: continue
            if rc == 1: break
            if rc == 2: raise OverflowError("|val'| >= 2^15: the 128-bit kernel is not safe for this n")
            raise ValueError("odd value of v*Q*v")
        self.nleaf_total += self.st.nleaf
        return self.st.nleaf

    def counts(self):
        return self.nleaf_total, self.nadds_total

    def result(self):
        out = {}
        for k, (re, im) in self.total.items():
            key = self.keys[k // self.nm]; m = self.mlist[k % self.nm]
            out.setdefault(key, {})[m] = [re, im]
        for key, S in out.items():
            for m in self.mlist:
                S.setdefault(m, [0, 0])
        return out
