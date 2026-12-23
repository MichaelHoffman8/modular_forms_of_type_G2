# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False, language_level=3
# distutils: extra_compile_args = -O3
"""
g2_kernel.pyx -- compiled inner loops for G2_FC_dict_I.

One call  kernel.run_v1(n1, iv)  does ALL the work for a single v1 vector (shell n1, index iv):
the loops over (n2, v2), (n3, v3), the u-points, the (b,c,d) key test, val = Tx*Tsharp_y - Ty*Tsharp_x
(exact int64 Gaussian-integer arithmetic) and the histogram update (open-addressing hash table).

Component order everywhere is k = 0:x_re, 1:x_im, 2:y_re, 3:y_im.
"""
import numpy as np
from libc.stdint cimport int64_t, int32_t, uint64_t

cdef int64_t LIMIT = (<int64_t>1) << 30      # |Tx|,|Ty|,|Tsharp_x|,|Tsharp_y| must stay below this


cdef class G2Kernel:
    cdef int64_t[:, ::1] SH            # all E8 shells stacked, (total, 8)
    cdef int64_t[::1] shoff, shsize    # offset / size of each shell
    cdef int64_t[:, :, ::1] T3         # (8,8,8)
    cdef int64_t[:, :, ::1] TV3, TV4, TV5      # (4,8,8)
    cdef int64_t[:, ::1] Q3, Q4            # (4,8)
    cdef int64_t[:, ::1] A2, A3        # (4,total): shell vector . Q4[k] and . Q5[k]
    cdef int64_t[::1] pstart, pcount   # u-points of each (n1,n2,n3)
    cdef int64_t[::1] pu1, pu2, pu3, pdd0, pokoff, poksize
    cdef int64_t[:, ::1] pT0, pS0      # (P,4)
    cdef int32_t[::1] okkid            # key id (or -1) for each allowed (b,c,d) slot
    cdef int64_t[::1] dtri             # work buffers
    cdef int64_t[:, ::1] tt
    cdef int H, n
    cdef int64_t maxabs
    # histogram: open addressing table
    cdef int32_t[::1] hk
    cdef int64_t[::1] hre, him, hcnt
    cdef int64_t cap, mask, nused
    cdef list acc

    def __init__(self, int n, SH, shoff, shsize, T3, TV3, TV4, TV5, Q3, Q4, Q5,
                 pstart, pcount, pu1, pu2, pu3, pdd0, pokoff, poksize, pT0, pS0, okkid,
                 int log2cap=20):
        cdef int64_t maxm
        self.n = n
        self.H = n // 2 + 1
        self.SH = SH; self.shoff = shoff; self.shsize = shsize
        self.T3 = T3; self.TV3 = TV3; self.TV4 = TV4; self.TV5 = TV5
        self.Q3 = Q3; self.Q4 = Q4
        self.A2 = np.ascontiguousarray((SH @ Q4.T).T)
        self.A3 = np.ascontiguousarray((SH @ Q5.T).T)
        self.pstart = pstart; self.pcount = pcount
        self.pu1 = pu1; self.pu2 = pu2; self.pu3 = pu3
        self.pdd0 = pdd0; self.pokoff = pokoff; self.poksize = poksize
        self.pT0 = pT0; self.pS0 = pS0; self.okkid = okkid
        maxm = int(np.max(shsize))
        self.dtri = np.zeros(maxm, dtype=np.int64)
        self.tt = np.zeros((4, maxm), dtype=np.int64)
        self.maxabs = 0
        self.cap = (<int64_t>1) << log2cap
        self.mask = self.cap - 1
        self.hk = np.full(self.cap, -1, dtype=np.int32)
        self.hre = np.zeros(self.cap, dtype=np.int64)
        self.him = np.zeros(self.cap, dtype=np.int64)
        self.hcnt = np.zeros(self.cap, dtype=np.int64)
        self.nused = 0
        self.acc = []

    cdef int _flush(self) except -1:
        cdef int64_t i
        if self.nused > 0:
            idx = np.nonzero(np.asarray(self.hk) >= 0)[0]
            self.acc.append((np.asarray(self.hk)[idx].copy(), np.asarray(self.hre)[idx].copy(),
                             np.asarray(self.him)[idx].copy(), np.asarray(self.hcnt)[idx].copy()))
            for i in range(self.cap):
                self.hk[i] = -1
            self.nused = 0
        return 0

    cdef inline int _add(self, int32_t kid, int64_t re, int64_t im) except -1:
        cdef uint64_t x = (<uint64_t>re) * <uint64_t>0x9E3779B97F4A7C15ULL \
                        ^ (<uint64_t>im) * <uint64_t>0xC2B2AE3D27D4EB4FULL \
                        ^ (<uint64_t>kid) * <uint64_t>0x165667B19E3779F9ULL
        cdef int64_t h
        x ^= x >> 32
        h = <int64_t>(x & <uint64_t>self.mask)
        while True:
            if self.hk[h] < 0:
                self.hk[h] = kid; self.hre[h] = re; self.him[h] = im; self.hcnt[h] = 1
                self.nused += 1
                if self.nused * 2 > self.cap:
                    self._flush()
                return 0
            if self.hk[h] == kid and self.hre[h] == re and self.him[h] == im:
                self.hcnt[h] += 1
                return 0
            h = (h + 1) & self.mask

    def run_v1(self, int n1, int iv):
        cdef int n = self.n, H = self.H
        cdef int n2, n3, k, a, b, j2, j3, g2, g3
        cdef int64_t v1[8]
        cdef int64_t v2[8]
        cdef int64_t M1[64]
        cdef int64_t a1[4]
        cdef int64_t a2[4]
        cdef int64_t w4[32]
        cdef int64_t r5[32]
        cdef int64_t tvec[32]
        cdef int64_t k5[4]
        cdef int64_t vM[8]
        cdef int64_t s, t, dd
        cdef int64_t m2, m3, off3, tid, p, p0, p1
        cdef int64_t u1, u2, u3, dd0, ooff, osz
        cdef int64_t Tb0, Tb1, Tb2, Tb3, Sb0, Sb1, Sb2, Sb3
        cdef int64_t Txr, Txi, Tyr, Tyi, Tsxr, Tsxi, Tsyr, Tsyi, valr, vali, mx
        cdef int32_t kid
        cdef int64_t base1 = self.shoff[n1] + iv
        for a in range(8):
            v1[a] = self.SH[base1, a]
        for a in range(8):
            for b in range(8):
                s = 0
                for k in range(8):
                    s += v1[k] * self.T3[k, a, b]
                M1[a * 8 + b] = s
        for k in range(4):
            s = 0
            for a in range(8):
                s += v1[a] * self.Q3[k, a]
            a1[k] = s
            for a in range(8):
                s = 0
                for b in range(8):
                    s += self.TV4[k, a, b] * v1[b]
                w4[k * 8 + a] = s                       # (TV4) v1
            for b in range(8):
                s = 0
                for a in range(8):
                    s += v1[a] * self.TV5[k, a, b]
                r5[k * 8 + b] = s                       # v1 (TV5)
        for n2 in range((n - 2 * n1) // 2 + 1):
            m2 = self.shsize[n2]
            if m2 == 0:
                continue
            for j2 in range(m2):
                g2 = <int>(self.shoff[n2] + j2)
                for a in range(8):
                    v2[a] = self.SH[g2, a]
                for k in range(4):
                    a2[k] = self.A2[k, g2]
                    s = 0
                    for b in range(8):
                        s += r5[k * 8 + b] * v2[b]
                    k5[k] = s
                    for b in range(8):
                        s = 0
                        for a in range(8):
                            s += v2[a] * self.TV3[k, a, b]
                        tvec[k * 8 + b] = s + w4[k * 8 + b]
                for b in range(8):
                    s = 0
                    for a in range(8):
                        s += v2[a] * M1[a * 8 + b]
                    vM[b] = s
                for n3 in range((n - 2 * n1 - 2 * n2) // 2 + 1):
                    tid = (<int64_t>n1 * H + n2) * H + n3
                    p0 = self.pstart[tid]
                    p1 = p0 + self.pcount[tid]
                    m3 = self.shsize[n3]
                    if p1 == p0 or m3 == 0:
                        continue
                    off3 = self.shoff[n3]
                    for j3 in range(m3):                # everything that depends on v3 only through linear data
                        g3 = <int>(off3 + j3)
                        s = 0
                        for b in range(8):
                            s += vM[b] * self.SH[g3, b]
                        self.dtri[j3] = s
                        for k in range(4):
                            t = k5[k]
                            for b in range(8):
                                t += tvec[k * 8 + b] * self.SH[g3, b]
                            self.tt[k, j3] = t
                    for p in range(p0, p1):
                        u1 = self.pu1[p]; u2 = self.pu2[p]; u3 = self.pu3[p]
                        dd0 = self.pdd0[p]; ooff = self.pokoff[p]; osz = self.poksize[p]
                        Tb0 = self.pT0[p, 0] + a1[0] + a2[0]
                        Tb1 = self.pT0[p, 1] + a1[1] + a2[1]
                        Tb2 = self.pT0[p, 2] + a1[2] + a2[2]
                        Tb3 = self.pT0[p, 3] + a1[3] + a2[3]
                        Sb0 = self.pS0[p, 0] - u1 * a1[0] - u2 * a2[0]
                        Sb1 = self.pS0[p, 1] - u1 * a1[1] - u2 * a2[1]
                        Sb2 = self.pS0[p, 2] - u1 * a1[2] - u2 * a2[2]
                        Sb3 = self.pS0[p, 3] - u1 * a1[3] - u2 * a2[3]
                        for j3 in range(m3):
                            dd = dd0 + self.dtri[j3]
                            if dd < 0 or dd >= osz:
                                continue
                            kid = self.okkid[ooff + dd]
                            if kid < 0:
                                continue
                            g3 = <int>(off3 + j3)
                            Txr = Tb0 + self.A3[0, g3]
                            Txi = Tb1 + self.A3[1, g3]
                            Tyr = Tb2 + self.A3[2, g3]
                            Tyi = Tb3 + self.A3[3, g3]
                            Tsxr = Sb0 - u3 * self.A3[0, g3] + self.tt[0, j3]
                            Tsxi = Sb1 - u3 * self.A3[1, g3] + self.tt[1, j3]
                            Tsyr = Sb2 - u3 * self.A3[2, g3] + self.tt[2, j3]
                            Tsyi = Sb3 - u3 * self.A3[3, g3] + self.tt[3, j3]
                            mx = Txr if Txr >= 0 else -Txr
                            s = Txi if Txi >= 0 else -Txi
                            if s > mx: mx = s
                            s = Tyr if Tyr >= 0 else -Tyr
                            if s > mx: mx = s
                            s = Tyi if Tyi >= 0 else -Tyi
                            if s > mx: mx = s
                            s = Tsxr if Tsxr >= 0 else -Tsxr
                            if s > mx: mx = s
                            s = Tsxi if Tsxi >= 0 else -Tsxi
                            if s > mx: mx = s
                            s = Tsyr if Tsyr >= 0 else -Tsyr
                            if s > mx: mx = s
                            s = Tsyi if Tsyi >= 0 else -Tsyi
                            if s > mx: mx = s
                            if mx > self.maxabs:
                                self.maxabs = mx
                            valr = Txr * Tsyr - Txi * Tsyi - Tyr * Tsxr + Tyi * Tsxi
                            vali = Txr * Tsyi + Txi * Tsyr - Tyr * Tsxi - Tyi * Tsxr
                            self._add(kid, valr, vali)
        if self.maxabs >= LIMIT:
            raise OverflowError("intermediate value %d too large for int64 arithmetic (limit 2^30)" % self.maxabs)

    def max_abs(self):
        return self.maxabs

    def export(self):
        """-> (kid, re, im, count) arrays; the same (kid,re,im) may appear several times (add the counts)"""
        self._flush()
        if not self.acc:
            z = np.zeros(0, dtype=np.int64)
            return z.astype(np.int32), z, z.copy(), z.copy()
        return tuple(np.concatenate([a[i] for a in self.acc]) for i in range(4))
