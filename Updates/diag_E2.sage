# diag_E2.sage -- second diagnostic for G2_FC_dict_E.  Changes no function.
# Run from the Updates folder:   caffeinate -dims sage diag_E2.sage     (about 3-5 minutes)
# For a random sample of the loop iterations it records, WITHOUT changing the maths:
#   * the norm l of the lattice vector (Q(v) = l)
#   * the key (B,C,D) and whether b^2-2c == l
#   * the value val: how often it is 0, and how many DISTINCT values occur per key
#   * the ring that val lives in
# Output: reference_E/E_probe.log
import os, sys, time, random, datetime
N_LIST = [4, 5]
MAX_ITER = 100000      # sampled iterations per n
PER_GROUP = 40         # at most this many vectors taken from each group
OUT = "reference_E"
os.makedirs(OUT, exist_ok=True)
def log(msg):
    line = "%s  %s" % (datetime.datetime.now().strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    open(os.path.join(OUT, "E_probe.log"), "a").write(line + "\n")

load("g2_motives_copy.sage")
pari.allocatemem(8 * 10**9)
X1_E, Y1_E = list_to_oct_pair_E([1, 1, -1], [], [-2, 1], Xoct, Yoct)
K0 = parent(X1_E[0])
log("ring of X[0]: %s" % (K0,))
try:
    log("defining polynomial: %s" % (K0.defining_polynomial(),))
except Exception as e:
    log("(no defining_polynomial: %r)" % (e,))
log("X[0:3] = %s" % ([X1_E[i] for i in range(3)],))
log("Y[0:3] = %s" % ([Y1_E[i] for i in range(3)],))

def probe(a_split_dict, X, Y, max_iter, per_group):
    # identical set-up to G2_FC_dict_E
    vec_X_1=octonion_to_vector(X[3],coxETFK,-1);vec_X1_Q=vec_X_1*Q_E8_gram
    vec_X_2=octonion_to_vector(X[4],coxETFK,-1);vec_X2_Q=vec_X_2*Q_E8_gram
    vec_X_3=octonion_to_vector(X[5],coxETFK,-1);vec_X3_Q=vec_X_3*Q_E8_gram
    vec_Y_1=octonion_to_vector(Y[3],coxETFK,-1);vec_Y1_Q=vec_Y_1*Q_E8_gram
    vec_Y_2=octonion_to_vector(Y[4],coxETFK,-1);vec_Y2_Q=vec_Y_2*Q_E8_gram
    vec_Y_3=octonion_to_vector(Y[5],coxETFK,-1);vec_Y3_Q=vec_Y_3*Q_E8_gram
    pair_E_X=vector([jordan_pairing_E(X,TcoxK[j],-1) for j in range(27)])
    pair_E_X0=pair_E_X[0:11];pair_E_X1=pair_E_X[11:27]
    pair_E_Y=vector([jordan_pairing_E(Y,TcoxK[j],-1) for j in range(27)])
    pair_E_Y0=pair_E_Y[0:11];pair_E_Y1=pair_E_Y[11:27]
    pair_E_sharp=vector([jordan_pairing(E_oct_sharp,TcoxK[j],-1) for j in range(27)])
    beta_vec=octonion_to_vector(beta_oct,coxETFK,-1)
    beta_star_vec=-octonion_to_vector(beta_oct_p_1,coxETFK,-1)
    beta_pair=beta_vec*Q_E8_gram
    beta_star_pair=beta_star_vec*Q_E8_gram
    beta_trilinear=matrix_list_to_matrix(t3_cox_trilinear2,beta_vec)
    X1_trilinear=matrix_list_to_matrix(t3_cox_trilinear2,vec_X_1)
    X2_trilinear=matrix_list_to_matrix(t3_cox_trilinear2,vec_X_2)
    X3_trilinear=matrix_list_to_matrix(t3_cox_trilinear2,vec_X_3)
    Y1_trilinear=matrix_list_to_matrix(t3_cox_trilinear2,vec_Y_1)
    Y2_trilinear=matrix_list_to_matrix(t3_cox_trilinear2,vec_Y_2)
    Y3_trilinear=matrix_list_to_matrix(t3_cox_trilinear2,vec_Y_3)
    stats = {}
    done = 0
    keys_list = list(a_split_dict.keys()); random.shuffle(keys_list)
    for key in keys_list:
        vec_list=a_split_dict[key]
        vec1_long=vec_list[0]
        L=len(vec_list)
        c1,c2,c3,x1=vec1_long[0],vec1_long[1],vec1_long[2],vec1_long[3:11]
        nx1=1/2*x1*Q_E8_gram*x1
        B0=pair_E_sharp[0:11]*vec1_long
        C0=2*(c1*c2+c2*c3+c3*c1-nx1)-c1*beta_pair*x1
        D0=c1*(c2*c3-nx1)
        X_E_T=pair_E_X0*vec1_long
        X_T_sharp=X[0]*(c2*c3-nx1)+X[1]*c1*c3+X[2]*c1*c2-c1*vec_X1_Q*x1
        Y_E_T=pair_E_Y0*vec1_long
        Y_T_sharp=Y[0]*(c2*c3-nx1)+Y[1]*c1*c3+Y[2]*c1*c2-c1*vec_Y1_Q*x1
        beta_trilinear_vec1=beta_trilinear*x1;vec1_beta_trilinear=x1*beta_trilinear
        vec1_trilinear=matrix_list_to_matrix(t3_cox_trilinear2,x1)
        ps = list(range(1, L))
        if len(ps) > per_group:
            ps = random.sample(ps, per_group)
        for p in ps:
            vecp=vec_list[p]
            vec2=vecp[0:8];vec3=vecp[8:16]
            nx2=1/2*vec2*Q_E8_gram*vec2;nx3=1/2*vec3*Q_E8_gram*vec3
            X_E_T_p=pair_E_X1*vecp;X_E_T_sum=X_E_T+X_E_T_p
            Y_E_T_p=pair_E_Y1*vecp;Y_E_T_sum=Y_E_T+Y_E_T_p
            B1=beta_star_pair*(vec2+vec3);B=B0+B1
            C2=-2*(nx2+nx3)+vec2*beta_trilinear*vec3
            C1=beta_pair*(-c2*vec2-c3*vec3)+vec3*beta_trilinear_vec1+vec1_beta_trilinear*vec2
            C=C0+C1+C2
            D1=-c2*nx2-c3*nx3+vec2*vec1_trilinear*vec3;D=D0+D1
            X_T_p_sharp=-X[1]*nx2-X[2]*nx3+vec2*X1_trilinear*vec3
            Y_T_p_sharp=-Y[1]*nx2-Y[2]*nx3+vec2*Y1_trilinear*vec3
            X_T_T_p=-c2*vec_X2_Q*vec2-c3*vec_X3_Q*vec3+vec3*X2_trilinear*x1+x1*X3_trilinear*vec2
            Y_T_T_p=-c2*vec_Y2_Q*vec2-c3*vec_Y3_Q*vec3+vec3*Y2_trilinear*x1+x1*Y3_trilinear*vec2
            X_T_sharp_sum=X_T_sharp+X_T_T_p+X_T_p_sharp
            Y_T_sharp_sum=Y_T_sharp+Y_T_T_p+Y_T_p_sharp
            val=X_E_T_sum*Y_T_sharp_sum-Y_E_T_sum*X_T_sharp_sum
            full = vector(ZZ, [int(z) for z in vec1_long] + [int(z) for z in vecp])
            ell = int(J_E_2(full))
            k = (ell, int(B), int(C), int(D))
            st = stats.get(k)
            if st is None:
                st = [0, 0, set()]; stats[k] = st
            st[0] += 1
            if val == 0: st[1] += 1
            st[2].add(val)
            done += 1
        if done >= max_iter:
            break
    return stats, done, val

for n in N_LIST:
    n = int(n)
    log("---- n = %d ----" % n)
    short_vecs = J_E_2.short_vector_list_up_to_length(n + 1, up_to_sign_flag=False)
    all_short_vecs = flatten(short_vecs, max_level=1); del short_vecs
    split = vec_list_to_dict2(all_short_vecs); del all_short_vecs
    random.seed(int(2))
    t0 = time.perf_counter()
    stats, done, last_val = probe(split, X1_E, Y1_E, MAX_ITER, PER_GROUP)
    dt = time.perf_counter() - t0
    log("probed %d iterations in %.1f s; parent of val: %s" % (done, dt, parent(last_val)))
    valid = initialize_dict4(n, 1)
    log("valid keys for this n: %s" % sorted([(int(a), int(b), int(c)) for (a, b, c) in valid.keys()]))
    log("columns: norm l | key (B,C,D) | b^2-2c==l ? | in dict ? | count | #val==0 | #distinct val")
    tot = 0; totz = 0; totd = 0
    for k in sorted(stats.keys()):
        ell, B, C, D = k
        cnt, nz, ds = stats[k]
        log("  l=%d  key=(%d,%d,%d)  b^2-2c==l: %s  in dict: %s  count=%d  zeros=%d  distinct=%d" % (
            ell, B, C, D, (B*B - 2*C == ell), ((B, C, D) in valid), cnt, nz, len(ds)))
        tot += cnt; totz += nz; totd += len(ds)
    log("TOTAL %d iterations, %d with val==0 (%.1f%%), sum of distinct values per key = %d" % (tot, totz, 100.0 * totz / max(tot, 1), totd))
    del split
log("done")
