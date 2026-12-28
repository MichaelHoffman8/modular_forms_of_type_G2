#this file contains code used to compute Fourier coefficients of automorphic forms of type G_2, using results from the paper ``Exceptional theta functions and arithmeticity of modular forms on $G_2$"
#specifically, there are dual pairs G_2^c x Sp_6 in E_{7,3} and F_4^c x G_2 in E_{8,4}, and the code computes Fourier coefficients of level one exceptional theta lifts from algebraic modular forms on G_2^c and F_4^c to Sp_6 and G_2, respectively.
#See the accompanying document, ``Computation of Fourier coefficients of automorphic forms of type $G_2$" for more details about what this code does, and how it works
#in the case of G_2^c x Sp_6, the theta lifts are vector-valued holomorphic Siegel modular forms.  Fourier coefficients of vector valued holomorphic Siegel modular forms for Sp_6 are polynomials in 6 variables, v1, v2, v3, w1, w2, w3, one such polynomial for each half-integral symmetric matrix T.  The code can produce this polynomial when the upper left entry of T is 1.  (The code could be modified to handle general T, but this has not been implemented.)  The polynomials produced all have coefficents in Q(sqrt(-1)), so can be handled exactly by Sage
#in the case of F_4^c x G_2, the theta lifts are quaternionic modular forms.  Fourier coefficients of such forms are complex numbers, one for each integral binary cubic form au^3 + bu^2v + cuv^2 + dv^3.  The code can calculate this complex number, when the binary cubic has a=1.  (Again, the code could be modified to handle the general case, but this has not been implemented.). The Fourier coefficient produced always lives in Q(sqrt(-1)), so again this can be handled exactly by Sage

#HOW TO RUN THE G2^c-SP6 CODE:
#this corresponds to the mathematics in section 3 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"

#The following function computes all rank one T in J_R with a fixed given projection.  One inputs a list of 6 integers, the first of which must be 1.  These integers represent a half-integral symmetric matrix.  In terms of ternary quadratic forms, [1,b,c,d,e,f] corresponds to x^2 + by^2 + cz^2 + dyz+ezx+fxy.  The function finds all rank one T in J_R with projection the half-integral symmetric matrix corresponding to T0=[1,b,c,d,e,f].
#Tsplit_list=make_T_list_a1_vecs_split([1,b,c,d,e,f]) 

#This is the main function for the G2c-Sp6 lift.  With Tsplit_list as above, this function computes the T0 Fourier coefficient of the Siegel modular form F_{k1,k2}^{u,v}(Z).  Here u = exp(n) e_3^* and v = exp(n) e_1, where n is a nilpotent element of G_2^c(K) determined by the list of 6 rational numbers r1,r2,r3,r4,r5,r6.
#a_Sp6_g_FC(Tsplit_list,k1,k2,[r1,r2,r3,r4,r5,r6]).expand()

#HOW TO RUN THE F4^c-G2 CODE FOR THE (J,I) THETA LIFT:
#this corresponds to the mathematics in section 4 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"

#the lists below list_1_2, list_1_3, list_2_1 are lists of numbers, at most of length 8.  they move Xoct and Yoct around by unipotent elements of F_4^c(K) to give a new singular pair
#X1,Y1=list_to_oct_pair_vec(list_1_2,list_1_3,list_2_1,Xoct,Yoct);

#the following computes the Fourier coefficients of the theta lifts Theta_I(m;X1,Y1) for m in the m_list.  The output is a dictionary, whose keys are tuples (b,c,d) corresponding to a monic binary cubic u^3+bu^2v+cuv^2+dv^3 with positive discriminant, b in {0,1} and b^2-2c <= n.
#my_coefficient_dict=G2_FC_dict_I(n, m_list, X1, Y1); 

#HOW TO RUN THE F4^c-G2 CODE FOR THE (J,E) THETA LIFT:
#this corresponds to the mathematics in section 4 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"

#pari.allocatemem(40737418240)
#n=5 #(you might run out of memory if n > 6)
#short_vecs=J_E_2.short_vector_list_up_to_length(n+1, up_to_sign_flag=False) #when n=5, this takes about 30 seconds on my laptop
#all_short_vecs=flatten(short_vecs,max_level=1)
#my_splitting_dictionary=vec_list_to_dict2(all_short_vecs) #this takes another 30 seconds on my laptop for n=5
#X1_E,Y1_E=list_to_oct_pair_E(list_1_2,list_1_3,list_2_1,Xoct,Yoct) #the list_1_2 etc must each have length at most 8
#G2_FC_dict_E(my_splitting_dictionary,X1_E,Y1_E,n,m_list) #this take about 7 minutes on my laptop for n=5

#if you want to know the dimension of the space of weight k >= 3, level one cuspidal quaternionic modular forms on G2, according to Rahul Dalal's explicit formula, call:
#Dalal_dim_k(k)

#THE FIELDS, POLYNOMIAL RINGS, AND QUATERNION ALGEBRAS USED TO DO AND OUTPUT COMPUTATIONS
#this corresponds to the mathematics in section 2 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"
H.<i,j,k>=QuaternionAlgebra(QQ,-1,-1);
K.<t>=QuadraticField(-1);
HK.<iK,jK,kK>=QuaternionAlgebra(K,-1,-1);

#create the polynomial ring which contains the Fourier coefficients of vector-valued Siegel modular forms on Sp6
BB.<v1,v2,v3,w1,w2,w3>=PolynomialRing(K)

#GENERAL CODE FOR OCTONIONS, BINARY CUBICS, AND THE EXCEPTIONAL CUBIC NORM STRUCTURE.
#this corresponds to the mathematics in section 2 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"

def disc_cubic(a,b,c,d):
    return -27*a^2*d^2+18*a*b*c*d+b^2*c^2-4*a*c^3-4*d*b^3

def oct_multiply(oct1,oct2,gamma):
    x1=oct1[0]
    y1=oct1[1]
    x2=oct2[0]
    y2=oct2[1]
    oct_prod=[x1*x2+gamma*y2.conjugate()*y1,y2*x1+y1*x2.conjugate()]
    return vector(oct_prod)

def oct_trace(oct1):
    return (oct1[0]).reduced_trace()

def oct_norm(oct1,gamma):
    return (oct1[0]).reduced_norm()-gamma*((oct1[1]).reduced_norm())

def oct_conjugate(oct1):
    x1=oct1[0]
    y1=oct1[1]
    return vector([x1.conjugate(),-y1])

def oct_pairing(oct1,oct2,gamma):
    oct3=oct_multiply(oct1,oct_conjugate(oct2),gamma)
    pairing=oct_trace(oct3)
    return pairing

def oct_trace_pairing(oct1,oct2,gamma):
    oct3=oct_multiply(oct1,oct2,gamma)
    pairing=oct_trace(oct3)
    return pairing

def oct_trilinear(oct1,oct2,oct3,gamma):
    prod=oct_multiply(oct_multiply(oct1,oct2,gamma),oct3,gamma)
    return oct_trace(prod)

def jordan_det(T,gamma):
    c1=T[0]
    c2=T[1]
    c3=T[2]
    x1=T[3]
    x2=T[4]
    x3=T[5]
    det=c1*c2*c3-c1*oct_norm(x1,gamma)-c2*oct_norm(x2,gamma)-c3*oct_norm(x3,gamma)+oct_trilinear(x1,x2,x3,gamma)
    return det

def jordan_sharp(T,gamma):
    c1=T[0]
    c2=T[1]
    c3=T[2]
    x1=T[3]
    x2=T[4]
    x3=T[5]
    b1=c2*c3-oct_norm(x1,gamma)
    b2=c3*c1-oct_norm(x2,gamma)
    b3=c1*c2-oct_norm(x3,gamma)
    y1=oct_multiply(oct_conjugate(x3),oct_conjugate(x2),gamma)-c1*x1
    y2=oct_multiply(oct_conjugate(x1),oct_conjugate(x3),gamma)-c2*x2
    y3=oct_multiply(oct_conjugate(x2),oct_conjugate(x1),gamma)-c3*x3
    Tsharp=[b1,b2,b3,y1,y2,y3]
    return Tsharp

def jordan_cross(T1,T2,gamma):
    Tsum=[T1[k]+T2[k] for k in range(6)]
    Tsum_sharp=jordan_sharp(Tsum,gamma)
    T1sharp=jordan_sharp(T1,gamma)
    T2sharp=jordan_sharp(T2,gamma)
    T1crossT2=[Tsum_sharp[k]-T1sharp[k]-T2sharp[k] for k in range(6)]
    return T1crossT2
    
def jordan_pairing(T1,T2,gamma):
    p1=T1[0]*T2[0]+T1[1]*T2[1]+T1[2]*T2[2]
    p2=oct_pairing(T1[3],T2[3],gamma)+oct_pairing(T1[4],T2[4],gamma)+oct_pairing(T1[5],T2[5],gamma)
    return p1+p2
    
def act_Phi(c,b,z,gamma):
    #-c x (b x z) + (c,z)b+(b,c)z
    V=jordan_cross(c,jordan_cross(b,z,gamma),gamma)
    p=jordan_pairing(c,z,gamma)
    q=jordan_pairing(b,c,gamma)
    T=[-V[k]+p*b[k]+q*z[k] for k in range(6)]
    return T
    
def act_wedge_Phi(c,b,z,gamma):
    V1=act_Phi(c,b,z,gamma)
    V2=act_Phi(b,c,z,gamma)
    V=[V1[k]-V2[k] for k in range(6)]
    return V

def oct_gram_basis(octonion_basis,gamma):
    basis_gram_matrix=matrix([[oct_pairing(octonion_basis[j],octonion_basis[k],gamma) for j in range(8)] for k in range(8)])
    return basis_gram_matrix
    
def oct_trace_pairing_matrix(octonion_basis,gamma):
    basis_gram_matrix=matrix([[oct_trace_pairing(octonion_basis[j],octonion_basis[k],gamma) for j in range(8)] for k in range(8)])
    return basis_gram_matrix
    
def vector_to_octonion(myVector,octonion_basis):
    octo=sum(myVector[j]*octonion_basis[j] for j in range(8))
    return octo

def octonion_to_vector(myOctonion,octonion_basis,gamma):
    basis_gram_matrix=oct_gram_basis(octonion_basis,gamma)
    inner_prods=vector([oct_pairing(myOctonion,octonion_basis[j],gamma) for j in range(8)])
    coords=basis_gram_matrix.inverse()*inner_prods
    return coords
    
    
#SPECIAL BASES AND MATRICES USED IN THE COMPUTATIONS
#this corresponds to the mathematics in section 2 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"

#create the Coxeter basis of the positive definite octonions
eETF=vector([H(0),H(1)]);hETF=1/2*vector([i+j+k,H(1)]);
coxETF0=oct_multiply(vector([j,H(0)]),hETF,-1);
coxETF1=eETF;
coxETF2=-hETF;
coxETF3=vector([j,H(0)]);
coxETF4=oct_multiply(vector([i,H(0)]),hETF,-1);
coxETF5=vector([H(1),H(0)]);
coxETF6=oct_multiply(eETF,hETF,-1);
coxETF7=oct_multiply(vector([k,H(0)]),eETF,-1);
coxETF=[coxETF0,coxETF1,coxETF2,coxETF3,coxETF4,coxETF5,coxETF6,coxETF7];
cox_Gram=matrix([[oct_pairing(coxETF[i],coxETF[j],-1) for i in range(8)] for j in range(8)])

oct1_vec=octonion_to_vector([H(1),H(0)],coxETF,-1)

# create the split basis of the positive definite octonions tensored up to K=Q(i)
e2ETF=1/2*(vector([HK(0),HK(1)])-t*vector([HK(0),iK]));
e3starETF=1/2*(vector([HK(0),jK])-t*vector([HK(0),kK]));
e3ETF=1/2*(vector([HK(0),-jK])-t*vector([HK(0),kK]));
e2starETF=1/2*(vector([HK(0),-HK(1)])-t*vector([HK(0),iK]));
ep1ETF=1/2*(vector([HK(1),HK(0)])-t*vector([iK,HK(0)]));
ep2ETF=1/2*(vector([HK(1),HK(0)])+t*vector([iK,HK(0)]));
e1ETF=1/2*(vector([jK,HK(0)])-t*vector([kK,HK(0)]));
e1starETF=1/2*(vector([-jK,HK(0)])-t*vector([kK,HK(0)]));
splitK_ETF=[ep1ETF,e1ETF,e2ETF,e3ETF,e1starETF,e2starETF,e3starETF,ep2ETF]

#rewrite the Coxeter basis in the octonion algebra tensored up to K
eETFK=vector([HK(0),HK(1)]);hETFK=1/2*vector([iK+jK+kK,HK(1)]);
coxETF0K=oct_multiply(vector([jK,HK(0)]),hETFK,-1);
coxETF1K=eETFK;
coxETF2K=-hETFK;
coxETF3K=vector([jK,HK(0)]);
coxETF4K=oct_multiply(vector([iK,HK(0)]),hETFK,-1);
coxETF5K=vector([HK(1),HK(0)]);
coxETF6K=oct_multiply(eETFK,hETFK,-1);
coxETF7K=oct_multiply(vector([kK,HK(0)]),eETFK,-1);
coxETFK=[coxETF0K,coxETF1K,coxETF2K,coxETF3K,coxETF4K,coxETF5K,coxETF6K,coxETF7K]

#a singular pair, used for the theta lifting from F4^c to G2
r1=1/2*vector([HK(0),1-t*iK]);
r2=1/2*vector([HK(0),1-t*iK]);
r3=-t*vector([iK,HK(0)]);
s1=-t*vector([HK(0),iK]);
s2=1/2*vector([HK(0),1+t*iK]);
s3=-1/2*vector([1+t*iK,HK(0)]);
R1=octonion_to_vector(r1,coxETFK,-1);
R2=octonion_to_vector(r2,coxETFK,-1);
R3=octonion_to_vector(r3,coxETFK,-1);
S1=octonion_to_vector(s1,coxETFK,-1);
S2=octonion_to_vector(s2,coxETFK,-1);
S3=octonion_to_vector(s3,coxETFK,-1);
Xoct=[1,-1,0,r1,r2,r3];
Yoct=[0,-1,1,s1,s2,s3];
XX=[1,-1,0,R1,R2,R3];
YY=[0,-1,1,S1,S2,S3];

#the Gram matrix for E8 root lattice, i.e., Q_E8_gram=oct_gram_basis(coxETF,-1)
Q_E8_gram=matrix([[2,0,0,0,0,-1,0,0],[0,2,-1,0,0,0,0,0],[0,-1,2,-1,0,0,0,0],[0,0,-1,2,-1,0,0,0],[0,0,0,-1,2,-1,0,0],[-1,0,0,0,-1,2,-1,0],[0,0,0,0,0,-1,2,-1],[0,0,0,0,0,0,-1,2]])

#the Gram matrix for the trace pairing of the Coxeter basis, i.e. Q_trace=oct_trace_pairing_matrix(coxETF,-1)
Q_trace=matrix([[-1,0,0,0,1,-1,1,0],[0,-2,1,0,0,0,0,0],[0,1,-2,1,0,0,0,0],[0,0,1,-2,1,0,0,0],[1,0,0,1,-1,-1,1,0], [-1,0,0,0,-1,2,-1,0],[1,0,0,0,1,-1,-1,1],[0,0,0,0,0,0,1,-2]])

#the transpose of the change of basis matrix from the coxeter basis to the split basis; one has R_cox_to_split=matrix([octonion_to_vector(coxETFK[j],splitK_ETF,-1) for j in range(8)])
R_cox_to_split=matrix([[1/2*t - 1/2, -1/2*t, 0, -1/2, -1/2*t, 0, 1/2, -1/2*t - 1/2],
 [0, 0, 1, 0, 0, -1, 0, 0],
 [-1/2*t, -1/2*t - 1/2, -1/2, 0, -1/2*t + 1/2, 1/2, 0, 1/2*t],
 [0, 1, 0, 0, -1, 0, 0, 0],
 [-1/2, 1/2*t - 1/2, 1/2*t, 0, 1/2*t + 1/2, 1/2*t, 0, -1/2],
 [1, 0, 0, 0, 0, 0, 0, 1],
 [-1/2, 0, -1/2*t, -1/2*t + 1/2, 0, -1/2*t, -1/2*t - 1/2, -1/2],
 [0, 0, 0, t, 0, 0, t, 0]])
 
#the Gram matrix for the norm pairing in the split basis, i.e., split_Gram=oct_gram_basis(splitK_ETF,-1)
split_Gram=matrix([[0,0,0,0,0,0,0,1],[0,0,0,0,-1,0,0,0],[0,0,0,0,0,-1,0,0],[0,0,0,0,0,0,-1,0],
                   [0,-1,0,0,0,0,0,0],[0,0,-1,0,0,0,0,0],[0,0,0,-1,0,0,0,0],[1,0,0,0,0,0,0,0]])
                   

#l1_mat is the matrix for the g2 nilpotent element E_{21} in the split basis
l1_mat=matrix([[0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0],
 [0, 1, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, -1, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0]])
 
#l2_mat is the matrix for the g2 nilpotent element \delta_2 in the split basis
l2_mat=matrix([[0, 0, -1, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 1, 0],
 [0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 0, 0, -1, 0, 0, 0],
 [0, 0, 0, 0, 0, 0, 0, 0],
 [1, 0, 0, 0, 0, 0, 0, -1],
 [0, 0, 0, 0, 0, 0, 0, 0],
 [0, 0, 1, 0, 0, 0, 0, 0]])
 
#here we create the other negative nilpotent elements:
l3_mat=l1_mat*l2_mat-l2_mat*l1_mat;
l4_mat=(l3_mat*l2_mat-l2_mat*l3_mat)/2;
l5_mat=(l4_mat*l2_mat-l2_mat*l4_mat)/3
l6_mat=l5_mat*l1_mat-l1_mat*l5_mat;


t3_cox_trilinear2=[matrix([[oct_trilinear(coxETF[j1],coxETF[j2],coxETF[j3],-1) for j3 in range(8)] for j2 in range(8)]) for j1 in range(8)]

def matrix_list_to_matrix(matrix_list,vector):
    L=len(vector)
    return sum(vector[j]*matrix_list[j] for j in range(L))
                   

#SOME HELPER FUNCTIONS FOR THE MAIN G2-SP6 FUNCTIONS
#the G2-SP6 lift is discussed in section 3 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"

def mult_matrix(octo,oct_basis,gamma):
    mult_mat0=[]
    for j in range(8):
        vecj=octonion_to_vector(oct_multiply(octo,oct_basis[j],gamma),oct_basis,gamma)
        mult_mat0.append(vecj)
    mult_mat=matrix(mult_mat0).transpose()
    return mult_mat
    
list_of_mult_mats=[]
for k in range(8):
    Mk=mult_matrix(coxETF[k],coxETF,-1)
    list_of_mult_mats.append(Mk)
    
def mult_mat_vec_Cox(vec):
    M=sum([vec[j]*list_of_mult_mats[j] for j in range(8)])
    return M
    
def mult_cox_vecs(vec1,vec2):
    return mult_mat_vec_Cox(vec1)*vec2
    
def cox_vec_conjugate(vec):
    return (oct1_vec*Q_trace*vec)*oct1_vec-vec
    
#THE MAIN FUNCTIONS FOR G2-SP6
#this corresponds to the mathematics in section 3 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"

#this function takes in a list T0=[1,b,c,d,e,f] of integers, and finds all rank one T=[1,b,c,x1,x2,x3] in J_R whose projection is T0.  The output is a list of lists of size 3 [v1,v2,v3] where vj is the vector representation of xj in the ordered Coxeter basis

def make_T_list_a1_vecs_cox(T0):
    Tlist=[]
    Q_E8=QuadraticForm(ZZ,Q_E8_gram)
    a=T0[0]
    b=T0[1]
    c=T0[2]
    d=T0[3]
    e=T0[4]
    f=T0[5]
    if a!=1:
        raise ValueError("a must be 1 for this function")
    m=max(b,c)
    short_vecs=Q_E8.short_vector_list_up_to_length(m+1, up_to_sign_flag=False)
    vec_list_2=short_vecs[c]
    vec_list_3=short_vecs[b]
    for v2 in vec_list_2:
        if oct1_vec*Q_trace*v2==e:
            for v3 in vec_list_3:
                if oct1_vec*Q_trace*v3==f:
                    if v2*Q_trace*v3==d:
                        v1=cox_vec_conjugate(mult_cox_vecs(v2,v3))
                        Tlist.append([v1,v2,v3])
    return Tlist
    
#this function has the same input as make_T_list_a1_vecs_cox, but produces output in the ordered split basis instead of the ordered coxeter basis
    
def make_T_list_a1_vecs_split(T0):
    T_cox_list=make_T_list_a1_vecs_cox(T0)
    T_split_list=[]
    for T_vec in T_cox_list:
        v1_split=T_vec[0]*R_cox_to_split
        v2_split=T_vec[1]*R_cox_to_split
        v3_split=T_vec[2]*R_cox_to_split
        T_split_list.append([v1_split,v2_split,v3_split])
    return T_split_list
    

#this function makes the contribution to a Fourier coefficient on Sp6 of a single rank one T; here u,v are a null pair in the split basis, and u_pairing=u*split_Gram, v_pairing=v*split_Gram

def make_poly_Summand(Tvec,k1,k2,u_pairing,v_pairing):
    x1=Tvec[0]
    x2=Tvec[1]
    x3=Tvec[2]
    x1u=u_pairing*x1
    x2u=u_pairing*x2
    x3u=u_pairing*x3
    tvu=2*(x1u*v1+x2u*v2+x3u*v3)
    x1v=v_pairing*x1
    x2v=v_pairing*x2
    x3v=v_pairing*x3
    twuv=4*((x2u*x3v-x3u*x2v)*w1+(x3u*x1v-x1u*x3v)*w2+(x1u*x2v-x2u*x1v)*w3)
    return (tvu)^k1*(twuv)^k2
    
#this function computes the Fourier coefficient on Sp6 using the null pair u,v and a list of rank one T's in the split basis
    
def an_Sp6_FC(a_Tvec_list,k1,k2,u,v):
    u_pairing=u*split_Gram
    v_pairing=v*split_Gram
    total=0
    for Tvec in a_Tvec_list:
        total=total+make_poly_Summand(Tvec,k1,k2,u_pairing,v_pairing)
    return total
    
#this is our standard choice of null pair, corresponding to e3^* and e1, respectively
u_vec=vector([0,0,0,0,0,0,1,0]);v_vec=vector([0,1,0,0,0,0,0,0])


 
#this function creates a new null pair from a given one (U_vec, V_vec), using a list of 6 numbers r_vec
def new_pair(r_vec,U_vec,V_vec):
    nil=r_vec[0]*l1_mat+r_vec[1]*l2_mat+r_vec[2]*l3_mat+r_vec[3]*l4_mat+r_vec[4]*l5_mat+r_vec[5]*l6_mat
    g=exp(nil)
    return [g*U_vec,g*V_vec]
    
#this is the main function for the G2-Sp6 dual pair.  It starts with the standard null pair u_vec, v_vec, creates a new null pair using the list r_vec, then creates the Fourier coefficient on Sp6 from the new null pair and the list of rank one T's

def a_Sp6_g_FC(a_T_vec_list,k1,k2,r_vec):
    gpair=new_pair(r_vec,vector([0,0,0,0,0,0,1,0]),vector([0,1,0,0,0,0,0,0]))
    gFC=an_Sp6_FC(a_T_vec_list,k1,k2,gpair[0],gpair[1])
    return gFC
    
#HELPER FUNCTIONS FOR THE MAIN F4^c TO G2 FUNCTIONS
#this corresponds to the mathematics in section 4 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"

def Vnum(i,j,num):
    theta_basis=splitK_ETF
    if i==1:
        return [0,0,0,num*theta_basis[j],vector([HK(0),HK(0)]),vector([HK(0),HK(0)])]
    if i==2:
        return [0,0,0,vector([HK(0),HK(0)]),num*theta_basis[j],vector([HK(0),HK(0)])]
    if i==3:
        return [0,0,0,vector([HK(0),HK(0)]),vector([HK(0),HK(0)]),num*theta_basis[j]]
     
def list_to_UV_list(list_1_2,list_1_3,list_2_1):
    u_v_list=[]
    e11=[1,0,0,vector([HK(0),HK(0)]),vector([HK(0),HK(0)]),vector([HK(0),HK(0)])]
    e22=[0,1,0,vector([HK(0),HK(0)]),vector([HK(0),HK(0)]),vector([HK(0),HK(0)])]
    e33=[0,0,1,vector([HK(0),HK(0)]),vector([HK(0),HK(0)]),vector([HK(0),HK(0)])]
    L12=len(list_1_2)
    L13=len(list_1_3)
    L21=len(list_2_1)
    for j in range(L12):
        u_v_list.append([e11,Vnum(2,j,list_1_2[j])])
    for j in range(L13):
        u_v_list.append([e11,Vnum(3,j,list_1_3[j])])
    for j in range(L21):
        u_v_list.append([e22,Vnum(1,j,list_2_1[j])])
    return u_v_list
    
def Vj(j,my_oct):
    if j==1:
        return [0,0,0,my_oct,vector([HK(0),HK(0)]),vector([HK(0),HK(0)])]
    if j==2:
        return [0,0,0,vector([HK(0),HK(0)]),my_oct,vector([HK(0),HK(0)])]
    if j==3:
        return [0,0,0,vector([HK(0),HK(0)]),vector([HK(0),HK(0)]),my_oct]
        
def act_exp_Phi(c,b,z,gamma):
    #assuming Phi^3==0
    T0=z
    T1=act_Phi(c,b,T0,gamma)
    T2=act_Phi(c,b,T1,gamma)
    T=[T0[k]+T1[k]+T2[k]/2 for k in range(6)]
    return T    
    
def g_action2(u,v,Toct0,gamma):
    #assume Phi_{u wedge v}^3=0
    Toct1=act_wedge_Phi(u,v,Toct0,gamma)
    Toct2=act_wedge_Phi(u,v,Toct1,gamma)
    Toct_sum=Tsum=[Toct0[k]+Toct1[k]+Toct2[k]/2 for k in range(6)]
    return Toct_sum
    
def g_action_many(u_v_list,Toct,gamma):
    T=Toct
    L=len(u_v_list)
    for k in range(L):
        T=g_action2(u_v_list[k][0],u_v_list[k][1],T,gamma)
    return T
    
def Tvec_to_T(Tvec,theta_basis):
    T=[Tvec[0],Tvec[1],Tvec[2]]
    oct1=vector_to_octonion(Tvec[3],theta_basis)
    oct2=vector_to_octonion(Tvec[4],theta_basis)
    oct3=vector_to_octonion(Tvec[5],theta_basis)
    T.append(oct1)
    T.append(oct2)
    T.append(oct3)
    return T
    
def T_to_Tvec(T,theta_basis,gamma):
    v1=octonion_to_vector(T[3],theta_basis,gamma)
    v2=octonion_to_vector(T[4],theta_basis,gamma)
    v3=octonion_to_vector(T[5],theta_basis,gamma)
    Tvec=[T[0],T[1],T[2],v1,v2,v3]
    return Tvec
    
def list_to_oct_pair(list_1_2,list_1_3,list_2_1,X,Y):
    a_u_v_list=list_to_UV_list(list_1_2,list_1_3,list_2_1)
    gTX_oct=g_action_many(a_u_v_list,X,-1)
    gTY_oct=g_action_many(a_u_v_list,Y,-1)
    return [gTX_oct,gTY_oct]

    
    
#Suppose that f(u,v) = au^3+bu^2v+cuv^2+dv^3 is an integral binary cubic form with $a=1$.  Then there is GL_2(Z) translate of f(u,v) that has a=1 and b= 0 or b=1.  The following function finds all binary cubics f(u,v) with a=1, b in {0,1}, disc_cubic(f) > 0, and b^2 -2c at most the integer n.  (If lambda1, lambda2, lambda3 are the roots of f(u,1), then b^2-2c = lambda1^2 + lambda2^2 + lambda3^2.). It puts the tuples (b,c,d) into a dictionary as keys, with the corresponding value the 0 integer vector of length L.

def initialize_dict4(n,L):
    coeff_dict={}
    Blim=1
    Clim=n
    Dlim=floor((n/3)^(3/2))
    for b in range(0,Blim+1):
        for c in range(-Clim,Clim+1):
            for d in range(-Dlim,Dlim+1):
                if b^2-2*c <= n:
                    dis=disc_cubic(1,b,c,d)
                    if dis>0:
                        coeff_dict.update({(b,c,d):zero_vector(ZZ,L)})
    return coeff_dict
    
#SOME FUNCTIONS AND NOTATION FOR THE JORDAN PAIR (J,E):
#this corresponds to the mathematics in section 4 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"

beta_oct=1/2*vector([HK(-1)+iK+jK+kK,HK(1)+iK+jK+kK])
beta_oct_p_1=beta_oct+vector([HK(1),HK(0)])
oct1_oct=vector([HK(1),HK(0)])
E_oct=[2,2,2,beta_oct,beta_oct,beta_oct]
E_oct_sharp=[2,2,2,-(beta_oct_p_1),-(beta_oct_p_1),-(beta_oct_p_1)]

e11=[1,0,0,vector([HK(0),HK(0)]),vector([HK(0),HK(0)]),vector([HK(0),HK(0)])]
e22=[0,1,0,vector([HK(0),HK(0)]),vector([HK(0),HK(0)]),vector([HK(0),HK(0)])]
e33=[0,0,1,vector([HK(0),HK(0)]),vector([HK(0),HK(0)]),vector([HK(0),HK(0)])]
TcoxK=[e11,e22,e33]
for j in range(8):
    TcoxK.append(Vj(1,coxETFK[j]))
for j in range(8):
    TcoxK.append(Vj(2,coxETFK[j]))
for j in range(8):
    TcoxK.append(Vj(3,coxETFK[j]))

def delta_E(T_input):
    #implemented for quaternion algebra HK
    Temp1=act_exp_Phi(Vj(3,-beta_oct/2),e11,T_input,-1)
    Temp2=act_exp_Phi(e11,Vj(2,-(beta_oct_p_1)/2),Temp1,-1)
    Temp3=act_exp_Phi(e22,Vj(1,(-beta_oct)/2),Temp2,-1)
    Temp4=act_exp_Phi(Vj(1,oct1_oct),e22,Temp3,-1)
    Temp5=act_exp_Phi(e22,Vj(1,-oct1_oct),Temp4,-1)
    Temp6=act_exp_Phi(Vj(1,3/2*oct1_oct),e22,Temp5,-1)
    Temp7=act_exp_Phi(e22,Vj(1,-oct1_oct),Temp6,-1)
    return Temp7
    
def delta_E_inverse(T_input):
    #implemented for quaternion algebra HK
    Temp7=act_exp_Phi(e22,Vj(1,oct1_oct),T_input,-1)
    Temp6=act_exp_Phi(Vj(1,-3/2*oct1_oct),e22,Temp7,-1)
    Temp5=act_exp_Phi(e22,Vj(1,oct1_oct),Temp6,-1)
    Temp4=act_exp_Phi(Vj(1,-oct1_oct),e22,Temp5,-1)
    Temp3=act_exp_Phi(e22,Vj(1,(beta_oct)/2),Temp4,-1)
    Temp2=act_exp_Phi(e11,Vj(2,(beta_oct_p_1)/2),Temp3,-1)
    Temp1=act_exp_Phi(Vj(3,beta_oct/2),e11,Temp2,-1)
    return Temp1
    
def jordan_pairing_E(T1,T2,gamma):
    #(u,v)_E = (delta_E u, delta_E v)_I
    S1=delta_E(T1)
    S2=delta_E(T2)
    pairing=jordan_pairing(S1,S2,gamma)
    return pairing

def triple_norm(T1,T2,T3,gamma):
    T=jordan_cross(T1,T2,gamma)
    pair=jordan_pairing(T,T3,gamma)
    return pair
  
        
#THE MAIN FUNCTIONS FOR THE F4^c TO G2 LIFT
#this corresponds to the mathematics in section 4 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"

#this function produces an F_4^c(K)-translate of two elements X,Y in J_K.  If X,Y form a singular pair, then the output is acceptable to use as input into G2_FC_dict_I.  The input list_1_2, list_1_3, and list_2_1 must each be at most of length 8.

def list_to_oct_pair_vec(list_1_2,list_1_3,list_2_1,X,Y):
    gTX_oct,gTY_oct = list_to_oct_pair(list_1_2,list_1_3,list_2_1,X,Y)
    gTX_vec=T_to_Tvec(gTX_oct,coxETFK,-1)
    gTY_vec=T_to_Tvec(gTY_oct,coxETFK,-1)
    return [gTX_vec,gTY_vec]

#this function produces an F_4^c(K)-translate of two elements X,Y in J_K.  It then applies delta_E_inverse.  The output is acceptable to use at input into G2_FC_dict_E.  The input list_1_2, list_1_3, and list_2_1 must each be at most of length 8.

def list_to_oct_pair_E(list_1_2,list_1_3,list_2_1,X,Y):
    gTX_oct,gTY_oct=list_to_oct_pair(list_1_2,list_1_3,list_2_1,X,Y)
    gX_E=delta_E_inverse(gTX_oct)
    gY_E=delta_E_inverse(gTY_oct)
    return [gX_E,gY_E]

#for this function, x,y is a singular pair in the vector notation, such as x=XX and y=YY.  m_list is a list of non-negative integers. the function computes Fourier coefficients of Theta_I(m;x,y) for m in the m_list.  (This is a modular form on G2 of weight 4+m.)  It computes these Fourier coefficients for all positive discriminant monic integral binary cubics f(u,v) = u^3 + bu^2v+cuv^3+dv^3 with b in {0,1} and b^2-2c <= n.  The output is a dictionary with keys (b,c,d) and corresponding value a vector of the coefficients.  The j-th component of this vector corresponds to the j-th entry in m_list.  These coefficients are always elements of the quadratic field K.

def G2_FC_dict_I(n, m_list, x, y):
    L=len(m_list)
    coeff_dict = initialize_dict4(n,L)
    TVx3 = matrix_list_to_matrix(t3_cox_trilinear2, x[3])
    TVx4 = matrix_list_to_matrix(t3_cox_trilinear2, x[4])
    TVx5 = matrix_list_to_matrix(t3_cox_trilinear2, x[5])
    TVy3 = matrix_list_to_matrix(t3_cox_trilinear2, y[3])
    TVy4 = matrix_list_to_matrix(t3_cox_trilinear2, y[4])
    TVy5 = matrix_list_to_matrix(t3_cox_trilinear2, y[5])
    Qx3 = Q_E8_gram * x[3]
    Qx4 = Q_E8_gram * x[4]
    Qx5 = Q_E8_gram * x[5]
    Qy3 = Q_E8_gram * y[3]
    Qy4 = Q_E8_gram * y[4]
    Qy5 = Q_E8_gram * y[5]
    Q_E8 = QuadraticForm(ZZ, Q_E8_gram)
    short_vecs = Q_E8.short_vector_list_up_to_length(floor(n / 2) + 1, up_to_sign_flag=False)
    for n1 in range(floor(n / 2) + 1):
        for v1 in short_vecs[n1]:
            # do stuff that just depends on v1
            TVv1 = matrix_list_to_matrix(t3_cox_trilinear2, v1)
            v1Qx3 = v1 * Qx3
            v1Qy3 = v1 * Qy3
            TVy4_v1 = TVy4 * v1
            v1_TVy5 = v1 * TVy5
            TVx4_v1 = TVx4 * v1
            v1_TVx5 = v1 * TVx5
            for n2 in range(floor((n - 2 * n1) / 2) + 1):
                for v2 in short_vecs[n2]:
                    # do stuff that depends just on v1 and v2
                    TVv1v2 = v2 * TVv1
                    v2Qx4 = v2 * Qx4
                    v2Qy4 = v2 * Qy4
                    v2_TVy3 = v2 * TVy3  # slow
                    v1_TVy5_v2 = v1_TVy5 * v2
                    v2_TVx3 = v2 * TVx3  # slow
                    v1_TVx5_v2 = v1_TVx5 * v2
                    for n3 in range(floor((n - 2 * n1 - 2 * n2) / 2) + 1):
                        for v3 in short_vecs[n3]:
                            # do stuff that depends just on v1, v2, v3
                            TVv1v2_v3 = TVv1v2 * v3
                            v3Qx5 = v3 * Qx5
                            v3Qy5 = v3 * Qy5
                            TTy3 = v2_TVy3 * v3 + v3 * TVy4_v1 + v1_TVy5_v2
                            TTx3 = v2_TVx3 * v3 + v3 * TVx4_v1 + v1_TVx5_v2
                            temp1 = floor(sqrt(n - 2 * n1 - 2 * n2 - 2 * n3))
                            for u1 in range(-temp1, temp1 + 1):
                                temp2 = floor(sqrt(n - 2 * n1 - 2 * n2 - 2 * n3 - u1 ** 2))
                                for u2 in range(-temp2, temp2 + 1):
                                    temp3 = floor(sqrt(n - 2 * n1 - 2 * n2 - 2 * n3 - u1 ** 2 - u2 ** 2))
                                    for u3 in range(-temp3, temp3 + 1):
                                        d0 = u1 * u2 * u3 - u1 * n1 - u2 * n2 - u3 * n3
                                        TTx1 = (u2 * u3 - n1) * x[0] + (u3 * u1 - n2) * x[1] + (u1 * u2 - n3) * x[2]
                                        TTy1 = (u2 * u3 - n1) * y[0] + (u3 * u1 - n2) * y[1] + (u1 * u2 - n3) * y[2]
                                        Tx0 = u1 * x[0] + u2 * x[1] + u3 * x[2]
                                        Ty0 = u1 * y[0] + u2 * y[1] + u3 * y[2]
                                        b = u1 + u2 + u3
                                        c = u2 * u3 + u3 * u1 + u1 * u2 - (n1 + n2 + n3)
                                        d = d0 + TVv1v2_v3
                                        Tx = Tx0 + v1Qx3 + v2Qx4 + v3Qx5
                                        Ty = Ty0 + v1Qy3 + v2Qy4 + v3Qy5
                                        TTy2 = u1 * (v1Qy3) + u2 * (v2Qy4) + u3 * (v3Qy5)
                                        Tsharp_y = TTy1 - TTy2 + TTy3
                                        TTx2 = u1 * (v1Qx3) + u2 * (v2Qx4) + u3 * (v3Qx5)
                                        Tsharp_x = TTx1 - TTx2 + TTx3
                                        val = Tx * Tsharp_y - Ty * Tsharp_x
                                        val_vector=vector([val^(m_list[j]) for j in range(L)])
                                        if (b, c, d) in coeff_dict.keys():
                                            coeff_dict[(b, c, d)] = (coeff_dict[(b, c, d)] + val_vector)
    return coeff_dict


def G2_FC_dict_I_v2(n, m_list, x, y):
    L=len(m_list)
    coeff_dict = initialize_dict4(n,L)
    hist = {key: {} for key in coeff_dict}
    TVx3 = matrix_list_to_matrix(t3_cox_trilinear2, x[3])
    TVx4 = matrix_list_to_matrix(t3_cox_trilinear2, x[4])
    TVx5 = matrix_list_to_matrix(t3_cox_trilinear2, x[5])
    TVy3 = matrix_list_to_matrix(t3_cox_trilinear2, y[3])
    TVy4 = matrix_list_to_matrix(t3_cox_trilinear2, y[4])
    TVy5 = matrix_list_to_matrix(t3_cox_trilinear2, y[5])
    Qx3 = Q_E8_gram * x[3]
    Qx4 = Q_E8_gram * x[4]
    Qx5 = Q_E8_gram * x[5]
    Qy3 = Q_E8_gram * y[3]
    Qy4 = Q_E8_gram * y[4]
    Qy5 = Q_E8_gram * y[5]
    Q_E8 = QuadraticForm(ZZ, Q_E8_gram)
    short_vecs = Q_E8.short_vector_list_up_to_length(floor(n / 2) + 1, up_to_sign_flag=False)
    for n1 in range(floor(n / 2) + 1):
        for v1 in short_vecs[n1]:
            # do stuff that just depends on v1
            TVv1 = matrix_list_to_matrix(t3_cox_trilinear2, v1)
            v1Qx3 = v1 * Qx3
            v1Qy3 = v1 * Qy3
            TVy4_v1 = TVy4 * v1
            v1_TVy5 = v1 * TVy5
            TVx4_v1 = TVx4 * v1
            v1_TVx5 = v1 * TVx5
            for n2 in range(floor((n - 2 * n1) / 2) + 1):
                for v2 in short_vecs[n2]:
                    # do stuff that depends just on v1 and v2
                    TVv1v2 = v2 * TVv1
                    v2Qx4 = v2 * Qx4
                    v2Qy4 = v2 * Qy4
                    v2_TVy3 = v2 * TVy3  # slow
                    v1_TVy5_v2 = v1_TVy5 * v2
                    v2_TVx3 = v2 * TVx3  # slow
                    v1_TVx5_v2 = v1_TVx5 * v2
                    for n3 in range(floor((n - 2 * n1 - 2 * n2) / 2) + 1):
                        for v3 in short_vecs[n3]:
                            # do stuff that depends just on v1, v2, v3
                            TVv1v2_v3 = TVv1v2 * v3
                            v3Qx5 = v3 * Qx5
                            v3Qy5 = v3 * Qy5
                            TTy3 = v2_TVy3 * v3 + v3 * TVy4_v1 + v1_TVy5_v2
                            TTx3 = v2_TVx3 * v3 + v3 * TVx4_v1 + v1_TVx5_v2
                            R = n - 2 * n1 - 2 * n2 - 2 * n3
                            temp1 = floor(sqrt(R))
                            for u1 in range(-temp1, temp1 + 1):
                                temp2 = floor(sqrt(R - u1 ** 2))
                                for u2 in range(-temp2, temp2 + 1):
                                    for b in (0, 1):
                                        u3 = b - u1 - u2
                                        if u1 ** 2 + u2 ** 2 + u3 ** 2 > R:
                                            continue
                                        c = u2 * u3 + u3 * u1 + u1 * u2 - (n1 + n2 + n3)
                                        d = u1 * u2 * u3 - u1 * n1 - u2 * n2 - u3 * n3 + TVv1v2_v3
                                        if (b, c, d) not in coeff_dict:
                                            continue
                                        TTx1 = (u2 * u3 - n1) * x[0] + (u3 * u1 - n2) * x[1] + (u1 * u2 - n3) * x[2]
                                        TTy1 = (u2 * u3 - n1) * y[0] + (u3 * u1 - n2) * y[1] + (u1 * u2 - n3) * y[2]
                                        Tx0 = u1 * x[0] + u2 * x[1] + u3 * x[2]
                                        Ty0 = u1 * y[0] + u2 * y[1] + u3 * y[2]
                                        Tx = Tx0 + v1Qx3 + v2Qx4 + v3Qx5
                                        Ty = Ty0 + v1Qy3 + v2Qy4 + v3Qy5
                                        TTy2 = u1 * v1Qy3 + u2 * v2Qy4 + u3 * v3Qy5
                                        Tsharp_y = TTy1 - TTy2 + TTy3
                                        TTx2 = u1 * v1Qx3 + u2 * v2Qx4 + u3 * v3Qx5
                                        Tsharp_x = TTx1 - TTx2 + TTx3
                                        val = Tx * Tsharp_y - Ty * Tsharp_x
                                        h = hist[(b, c, d)]
                                        h[val] = h.get(val, 0) + 1
    for key, h in hist.items():
        if h:
            coeff_dict[key] = vector([sum(cnt * val^m for val, cnt in h.items()) for m in m_list])
    return coeff_dict

def G2_FC_dict_I_v3(n, m_list, x, y):
    import math
    from operator import mul
    L = len(m_list)
    coeff_dict = initialize_dict4(n, L)
    n = int(n)
    allK = [K(e) for e in list(x[0:3]) + list(x[3]) + list(x[4]) + list(x[5])
            + list(y[0:3]) + list(y[3]) + list(y[4]) + list(y[5])]
    D = ZZ(1)
    for e in allK:
        for q in e.list():
            D = lcm(D, QQ(q).denominator())
    D = int(D)
    def gi(e):
        a, b = K(e).list()
        return (int(QQ(a) * D), int(QQ(b) * D))
    x0 = [gi(x[k]) for k in range(3)]
    y0 = [gi(y[k]) for k in range(3)]
    x3 = [gi(e) for e in x[3]]; x4 = [gi(e) for e in x[4]]; x5 = [gi(e) for e in x[5]]
    y3 = [gi(e) for e in y[3]]; y4 = [gi(e) for e in y[4]]; y5 = [gi(e) for e in y[5]]
    T = [[[int(ZZ(t3_cox_trilinear2[j][a, b])) for b in range(8)] for a in range(8)] for j in range(8)]
    G = [[int(Q_E8_gram[a, b]) for b in range(8)] for a in range(8)]
    Q_E8 = QuadraticForm(ZZ, Q_E8_gram)
    short_vecs = Q_E8.short_vector_list_up_to_length(floor(n / 2) + 1, up_to_sign_flag=False)
    sv = [[tuple(int(c) for c in v) for v in shell] for shell in short_vecs]
    def dot(u, w):
        return sum(map(mul, u, w))
    def transpose(M):
        return [list(col) for col in zip(*M)]
    def split(vec):                       # list of (re,im) -> (list of re, list of im)
        return [p[0] for p in vec], [p[1] for p in vec]
    def tv(vec):                          # sum_j vec[j]*T[j]  (8x8 ints)
        return [[sum(vec[j] * T[j][a][b] for j in range(8)) for b in range(8)] for a in range(8)]
    def Gmul(vec):
        return [dot(G[a], vec) for a in range(8)]
    Tcols = [[[T[j][a][b] for j in range(8)] for b in range(8)] for a in range(8)]

    x0r, x0i = split(x0); y0r, y0i = split(y0)
    x3r, x3i = split(x3); x4r, x4i = split(x4); x5r, x5i = split(x5)
    y3r, y3i = split(y3); y4r, y4i = split(y4); y5r, y5i = split(y5)
    Qx3r, Qx3i, Qx4r, Qx4i, Qx5r, Qx5i = [Gmul(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    Qy3r, Qy3i, Qy4r, Qy4i, Qy5r, Qy5i = [Gmul(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3r, TVx3i, TVx4r, TVx4i, TVx5r, TVx5i = [tv(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    TVy3r, TVy3i, TVy4r, TVy4i, TVy5r, TVy5i = [tv(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3rT, TVx3iT, TVx5rT, TVx5iT = [transpose(M) for M in (TVx3r, TVx3i, TVx5r, TVx5i)]
    TVy3rT, TVy3iT, TVy5rT, TVy5iT = [transpose(M) for M in (TVy3r, TVy3i, TVy5r, TVy5i)]

    hist = {key: {} for key in coeff_dict}
    ZERO = int(0); ONE = int(1)
    for n1 in range(n // 2 + 1):
        for v1 in sv[n1]:
            TVv1T = [[dot(v1, Tcols[a][b]) for a in range(8)] for b in range(8)]
            a1xr = dot(v1, Qx3r); a1xi = dot(v1, Qx3i)
            a1yr = dot(v1, Qy3r); a1yi = dot(v1, Qy3i)
            w4xr = [dot(row, v1) for row in TVx4r]; w4xi = [dot(row, v1) for row in TVx4i]
            w4yr = [dot(row, v1) for row in TVy4r]; w4yi = [dot(row, v1) for row in TVy4i]
            r5xr = [dot(v1, col) for col in TVx5rT]; r5xi = [dot(v1, col) for col in TVx5iT]
            r5yr = [dot(v1, col) for col in TVy5rT]; r5yi = [dot(v1, col) for col in TVy5iT]
            for n2 in range((n - 2 * n1) // 2 + 1):
                for v2 in sv[n2]:
                    TVv1v2 = [dot(v2, row) for row in TVv1T]
                    a2xr = dot(v2, Qx4r); a2xi = dot(v2, Qx4i)
                    a2yr = dot(v2, Qy4r); a2yi = dot(v2, Qy4i)
                    c3xr = [dot(v2, col) for col in TVx3rT]; c3xi = [dot(v2, col) for col in TVx3iT]
                    c3yr = [dot(v2, col) for col in TVy3rT]; c3yi = [dot(v2, col) for col in TVy3iT]
                    k5xr = dot(r5xr, v2); k5xi = dot(r5xi, v2)
                    k5yr = dot(r5yr, v2); k5yi = dot(r5yi, v2)
                    for n3 in range((n - 2 * n1 - 2 * n2) // 2 + 1):
                        N = n1 + n2 + n3
                        R = n - 2 * N
                        temp1 = math.isqrt(R)
                        for v3 in sv[n3]:
                            dtri = dot(TVv1v2, v3)
                            a3xr = dot(v3, Qx5r); a3xi = dot(v3, Qx5i)
                            a3yr = dot(v3, Qy5r); a3yi = dot(v3, Qy5i)
                            TTx3r = dot(c3xr, v3) + dot(v3, w4xr) + k5xr
                            TTx3i = dot(c3xi, v3) + dot(v3, w4xi) + k5xi
                            TTy3r = dot(c3yr, v3) + dot(v3, w4yr) + k5yr
                            TTy3i = dot(c3yi, v3) + dot(v3, w4yi) + k5yi
                            sxr = a1xr + a2xr + a3xr; sxi = a1xi + a2xi + a3xi
                            syr = a1yr + a2yr + a3yr; syi = a1yi + a2yi + a3yi
                            for u1 in range(-temp1, temp1 + 1):
                                temp2 = math.isqrt(R - u1 * u1)
                                for u2 in range(-temp2, temp2 + 1):
                                    for b in (ZERO, ONE):
                                        u3 = b - u1 - u2
                                        if u1 * u1 + u2 * u2 + u3 * u3 > R:
                                            continue
                                        c = u2 * u3 + u3 * u1 + u1 * u2 - N
                                        d = u1 * u2 * u3 - u1 * n1 - u2 * n2 - u3 * n3 + dtri
                                        h = hist.get((b, c, d))
                                        if h is None:
                                            continue
                                        e1 = u2 * u3 - n1; e2 = u3 * u1 - n2; e3 = u1 * u2 - n3
                                        Txr = u1 * x0r[0] + u2 * x0r[1] + u3 * x0r[2] + sxr
                                        Txi = u1 * x0i[0] + u2 * x0i[1] + u3 * x0i[2] + sxi
                                        Tyr = u1 * y0r[0] + u2 * y0r[1] + u3 * y0r[2] + syr
                                        Tyi = u1 * y0i[0] + u2 * y0i[1] + u3 * y0i[2] + syi
                                        Tsxr = e1 * x0r[0] + e2 * x0r[1] + e3 * x0r[2] - (u1 * a1xr + u2 * a2xr + u3 * a3xr) + TTx3r
                                        Tsxi = e1 * x0i[0] + e2 * x0i[1] + e3 * x0i[2] - (u1 * a1xi + u2 * a2xi + u3 * a3xi) + TTx3i
                                        Tsyr = e1 * y0r[0] + e2 * y0r[1] + e3 * y0r[2] - (u1 * a1yr + u2 * a2yr + u3 * a3yr) + TTy3r
                                        Tsyi = e1 * y0i[0] + e2 * y0i[1] + e3 * y0i[2] - (u1 * a1yi + u2 * a2yi + u3 * a3yi) + TTy3i
                                        valr = Txr * Tsyr - Txi * Tsyi - Tyr * Tsxr + Tyi * Tsxi
                                        vali = Txr * Tsyi + Txi * Tsyr - Tyr * Tsxi - Tyi * Tsxr
                                        kk = (valr, vali)
                                        h[kk] = h.get(kk, 0) + 1
    Dsq = ZZ(D) ** 2
    tgen = K.gen()
    for key, h in hist.items():
        if h:
            vals = [((ZZ(r) + ZZ(i) * tgen) / Dsq, cnt) for (r, i), cnt in h.items()]
            coeff_dict[key] = vector([sum(cnt * val ** m for val, cnt in vals) for m in m_list])
    return coeff_dict

def G2_FC_dict_I_v4(n, m_list, x, y):
    import math
    from operator import mul
    L = len(m_list)
    coeff_dict = initialize_dict4(n, L)
    n = int(n)
    allK = [K(e) for e in list(x[0:3]) + list(x[3]) + list(x[4]) + list(x[5])
            + list(y[0:3]) + list(y[3]) + list(y[4]) + list(y[5])]
    D = ZZ(1)
    for e in allK:
        for q in e.list():
            D = lcm(D, QQ(q).denominator())
    D = int(D)
    def gi(e):
        a, b = K(e).list()
        return (int(QQ(a) * D), int(QQ(b) * D))
    x0 = [gi(x[k]) for k in range(3)]
    y0 = [gi(y[k]) for k in range(3)]
    x3 = [gi(e) for e in x[3]]; x4 = [gi(e) for e in x[4]]; x5 = [gi(e) for e in x[5]]
    y3 = [gi(e) for e in y[3]]; y4 = [gi(e) for e in y[4]]; y5 = [gi(e) for e in y[5]]
    T = [[[int(ZZ(t3_cox_trilinear2[j][a, b])) for b in range(8)] for a in range(8)] for j in range(8)]
    G = [[int(Q_E8_gram[a, b]) for b in range(8)] for a in range(8)]
    Q_E8 = QuadraticForm(ZZ, Q_E8_gram)
    short_vecs = Q_E8.short_vector_list_up_to_length(floor(n / 2) + 1, up_to_sign_flag=False)
    sv = [[tuple(int(c) for c in v) for v in shell] for shell in short_vecs]
    def dot(u, w):
        return sum(map(mul, u, w))
    def transpose(M):
        return [list(col) for col in zip(*M)]
    def split(vec):                       # list of (re,im) -> (list of re, list of im)
        return [p[0] for p in vec], [p[1] for p in vec]
    def tv(vec):                          # sum_j vec[j]*T[j]  (8x8 ints)
        return [[sum(vec[j] * T[j][a][b] for j in range(8)) for b in range(8)] for a in range(8)]
    def Gmul(vec):
        return [dot(G[a], vec) for a in range(8)]
    Tcols = [[[T[j][a][b] for j in range(8)] for b in range(8)] for a in range(8)]

    x0r, x0i = split(x0); y0r, y0i = split(y0)
    x3r, x3i = split(x3); x4r, x4i = split(x4); x5r, x5i = split(x5)
    y3r, y3i = split(y3); y4r, y4i = split(y4); y5r, y5i = split(y5)
    Qx3r, Qx3i, Qx4r, Qx4i, Qx5r, Qx5i = [Gmul(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    Qy3r, Qy3i, Qy4r, Qy4i, Qy5r, Qy5i = [Gmul(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3r, TVx3i, TVx4r, TVx4i, TVx5r, TVx5i = [tv(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    TVy3r, TVy3i, TVy4r, TVy4i, TVy5r, TVy5i = [tv(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3rT, TVx3iT, TVx5rT, TVx5iT = [transpose(M) for M in (TVx3r, TVx3i, TVx5r, TVx5i)]
    TVy3rT, TVy3iT, TVy5rT, TVy5iT = [transpose(M) for M in (TVy3r, TVy3i, TVy5r, TVy5i)]

    import numpy as np
    S3np = [np.array(shell, dtype=np.int64).reshape(-1, 8) for shell in sv]
    QS = np.array([Qx5r, Qx5i, Qy5r, Qy5i], dtype=np.int64).T      # 8x4, constant

    hist = {key: {} for key in coeff_dict}
    ZERO = int(0); ONE = int(1)
    for n1 in range(n // 2 + 1):
        for v1 in sv[n1]:
            TVv1T = [[dot(v1, Tcols[a][b]) for a in range(8)] for b in range(8)]
            a1xr = dot(v1, Qx3r); a1xi = dot(v1, Qx3i)
            a1yr = dot(v1, Qy3r); a1yi = dot(v1, Qy3i)
            w4xr = [dot(row, v1) for row in TVx4r]; w4xi = [dot(row, v1) for row in TVx4i]
            w4yr = [dot(row, v1) for row in TVy4r]; w4yi = [dot(row, v1) for row in TVy4i]
            r5xr = [dot(v1, col) for col in TVx5rT]; r5xi = [dot(v1, col) for col in TVx5iT]
            r5yr = [dot(v1, col) for col in TVy5rT]; r5yi = [dot(v1, col) for col in TVy5iT]
            for n2 in range((n - 2 * n1) // 2 + 1):
                for v2 in sv[n2]:
                    TVv1v2 = [dot(v2, row) for row in TVv1T]
                    a2xr = dot(v2, Qx4r); a2xi = dot(v2, Qx4i)
                    a2yr = dot(v2, Qy4r); a2yi = dot(v2, Qy4i)
                    c3xr = [dot(v2, col) for col in TVx3rT]; c3xi = [dot(v2, col) for col in TVx3iT]
                    c3yr = [dot(v2, col) for col in TVy3rT]; c3yi = [dot(v2, col) for col in TVy3iT]
                    k5xr = dot(r5xr, v2); k5xi = dot(r5xi, v2)
                    k5yr = dot(r5yr, v2); k5yi = dot(r5yi, v2)
                    for n3 in range((n - 2 * n1 - 2 * n2) // 2 + 1):
                        N = n1 + n2 + n3
                        R = n - 2 * N
                        temp1 = math.isqrt(R)
                        # all v3-dependent quantities for the whole shell at once (exact int64)
                        W = np.empty((8, 9), dtype=np.int64)
                        W[:, 0] = TVv1v2
                        W[:, 1:5] = QS
                        W[:, 5] = np.add(c3xr, w4xr)
                        W[:, 6] = np.add(c3xi, w4xi)
                        W[:, 7] = np.add(c3yr, w4yr)
                        W[:, 8] = np.add(c3yi, w4yi)
                        for (dtri, a3xr, a3xi, a3yr, a3yi, t3xr, t3xi, t3yr, t3yi) in (S3np[n3] @ W).tolist():
                            TTx3r = t3xr + k5xr
                            TTx3i = t3xi + k5xi
                            TTy3r = t3yr + k5yr
                            TTy3i = t3yi + k5yi
                            sxr = a1xr + a2xr + a3xr; sxi = a1xi + a2xi + a3xi
                            syr = a1yr + a2yr + a3yr; syi = a1yi + a2yi + a3yi
                            for u1 in range(-temp1, temp1 + 1):
                                temp2 = math.isqrt(R - u1 * u1)
                                for u2 in range(-temp2, temp2 + 1):
                                    for b in (ZERO, ONE):
                                        u3 = b - u1 - u2
                                        if u1 * u1 + u2 * u2 + u3 * u3 > R:
                                            continue
                                        c = u2 * u3 + u3 * u1 + u1 * u2 - N
                                        d = u1 * u2 * u3 - u1 * n1 - u2 * n2 - u3 * n3 + dtri
                                        h = hist.get((b, c, d))
                                        if h is None:
                                            continue
                                        e1 = u2 * u3 - n1; e2 = u3 * u1 - n2; e3 = u1 * u2 - n3
                                        Txr = u1 * x0r[0] + u2 * x0r[1] + u3 * x0r[2] + sxr
                                        Txi = u1 * x0i[0] + u2 * x0i[1] + u3 * x0i[2] + sxi
                                        Tyr = u1 * y0r[0] + u2 * y0r[1] + u3 * y0r[2] + syr
                                        Tyi = u1 * y0i[0] + u2 * y0i[1] + u3 * y0i[2] + syi
                                        Tsxr = e1 * x0r[0] + e2 * x0r[1] + e3 * x0r[2] - (u1 * a1xr + u2 * a2xr + u3 * a3xr) + TTx3r
                                        Tsxi = e1 * x0i[0] + e2 * x0i[1] + e3 * x0i[2] - (u1 * a1xi + u2 * a2xi + u3 * a3xi) + TTx3i
                                        Tsyr = e1 * y0r[0] + e2 * y0r[1] + e3 * y0r[2] - (u1 * a1yr + u2 * a2yr + u3 * a3yr) + TTy3r
                                        Tsyi = e1 * y0i[0] + e2 * y0i[1] + e3 * y0i[2] - (u1 * a1yi + u2 * a2yi + u3 * a3yi) + TTy3i
                                        valr = Txr * Tsyr - Txi * Tsyi - Tyr * Tsxr + Tyi * Tsxi
                                        vali = Txr * Tsyi + Txi * Tsyr - Tyr * Tsxi - Tyi * Tsxr
                                        kk = (valr, vali)
                                        h[kk] = h.get(kk, 0) + 1
    Dsq = ZZ(D) ** 2
    tgen = K.gen()
    for key, h in hist.items():
        if h:
            vals = [((ZZ(r) + ZZ(i) * tgen) / Dsq, cnt) for (r, i), cnt in h.items()]
            coeff_dict[key] = vector([sum(cnt * val ** m for val, cnt in vals) for m in m_list])
    return coeff_dict


def G2_FC_dict_I_v5(n, m_list, x, y):
    import math
    from operator import mul
    L = len(m_list)
    coeff_dict = initialize_dict4(n, L)
    n = int(n)
    allK = [K(e) for e in list(x[0:3]) + list(x[3]) + list(x[4]) + list(x[5])
            + list(y[0:3]) + list(y[3]) + list(y[4]) + list(y[5])]
    D = ZZ(1)
    for e in allK:
        for q in e.list():
            D = lcm(D, QQ(q).denominator())
    D = int(D)
    def gi(e):
        a, b = K(e).list()
        return (int(QQ(a) * D), int(QQ(b) * D))
    x0 = [gi(x[k]) for k in range(3)]
    y0 = [gi(y[k]) for k in range(3)]
    x3 = [gi(e) for e in x[3]]; x4 = [gi(e) for e in x[4]]; x5 = [gi(e) for e in x[5]]
    y3 = [gi(e) for e in y[3]]; y4 = [gi(e) for e in y[4]]; y5 = [gi(e) for e in y[5]]
    T = [[[int(ZZ(t3_cox_trilinear2[j][a, b])) for b in range(8)] for a in range(8)] for j in range(8)]
    G = [[int(Q_E8_gram[a, b]) for b in range(8)] for a in range(8)]
    Q_E8 = QuadraticForm(ZZ, Q_E8_gram)
    short_vecs = Q_E8.short_vector_list_up_to_length(floor(n / 2) + 1, up_to_sign_flag=False)
    sv = [[tuple(int(c) for c in v) for v in shell] for shell in short_vecs]
    def dot(u, w):
        return sum(map(mul, u, w))
    def transpose(M):
        return [list(col) for col in zip(*M)]
    def split(vec):                       # list of (re,im) -> (list of re, list of im)
        return [p[0] for p in vec], [p[1] for p in vec]
    def tv(vec):                          # sum_j vec[j]*T[j]  (8x8 ints)
        return [[sum(vec[j] * T[j][a][b] for j in range(8)) for b in range(8)] for a in range(8)]
    def Gmul(vec):
        return [dot(G[a], vec) for a in range(8)]
    Tcols = [[[T[j][a][b] for j in range(8)] for b in range(8)] for a in range(8)]

    x0r, x0i = split(x0); y0r, y0i = split(y0)
    x3r, x3i = split(x3); x4r, x4i = split(x4); x5r, x5i = split(x5)
    y3r, y3i = split(y3); y4r, y4i = split(y4); y5r, y5i = split(y5)
    Qx3r, Qx3i, Qx4r, Qx4i, Qx5r, Qx5i = [Gmul(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    Qy3r, Qy3i, Qy4r, Qy4i, Qy5r, Qy5i = [Gmul(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3r, TVx3i, TVx4r, TVx4i, TVx5r, TVx5i = [tv(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    TVy3r, TVy3i, TVy4r, TVy4i, TVy5r, TVy5i = [tv(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3rT, TVx3iT, TVx5rT, TVx5iT = [transpose(M) for M in (TVx3r, TVx3i, TVx5r, TVx5i)]
    TVy3rT, TVy3iT, TVy5rT, TVy5iT = [transpose(M) for M in (TVy3r, TVy3i, TVy5r, TVy5i)]

    import numpy as np
    I64 = np.int64
    LIMIT = 1 << 30                        # |T| values must stay below this so val fits in int64
    CHUNK = 1000000                        # max size of the (v2 x v3) grid handled at once
    FLUSH = 2000000                        # flush the hit buffers after this many hits

    def arr(M):
        return np.array(M, dtype=I64)
    SH = [np.array(shell, dtype=I64).reshape(-1, 8) for shell in sv]
    T3 = arr(T)
    A_TV3 = [arr(TVx3r), arr(TVx3i), arr(TVy3r), arr(TVy3i)]
    A_TV4 = [arr(TVx4r), arr(TVx4i), arr(TVy4r), arr(TVy4i)]
    A_TV5 = [arr(TVx5r), arr(TVx5i), arr(TVy5r), arr(TVy5i)]
    A_Q3 = [arr(Qx3r), arr(Qx3i), arr(Qy3r), arr(Qy3i)]
    A_Q4 = [arr(Qx4r), arr(Qx4i), arr(Qy4r), arr(Qy4i)]
    A_Q5 = [arr(Qx5r), arr(Qx5i), arr(Qy5r), arr(Qy5i)]
    X0 = [x0r, x0i, y0r, y0i]              # each a list of 3 ints

    # allowed keys: (b,c) -> (dmin, boolean array indexed by d - dmin)
    tab = {}
    for (b, c, d) in coeff_dict:
        tab.setdefault((int(b), int(c)), []).append(int(d))
    for bc in list(tab):
        ds = tab[bc]; dmin = min(ds)
        a = np.zeros(max(ds) - dmin + 1, dtype=bool)
        for d in ds:
            a[d - dmin] = True
        tab[bc] = (dmin, a)

    # u-points for each (n1,n2,n3): only those whose (b,c) can occur, with all v-independent data
    ucache = {}
    def upoints(R):
        if R not in ucache:
            t = math.isqrt(R); pts = []
            for u1 in range(-t, t + 1):
                for u2 in range(-t, t + 1):
                    for b in (0, 1):
                        u3 = b - u1 - u2
                        if u1 * u1 + u2 * u2 + u3 * u3 <= R:
                            pts.append((u1, u2, u3))
            ucache[R] = pts
        return ucache[R]
    plists = {}
    for n1 in range(n // 2 + 1):
        for n2 in range((n - 2 * n1) // 2 + 1):
            for n3 in range((n - 2 * n1 - 2 * n2) // 2 + 1):
                N = n1 + n2 + n3
                lst = []
                for (u1, u2, u3) in upoints(n - 2 * N):
                    b = u1 + u2 + u3
                    c = u2 * u3 + u3 * u1 + u1 * u2 - N
                    if (b, c) not in tab:
                        continue
                    d0 = u1 * u2 * u3 - u1 * n1 - u2 * n2 - u3 * n3
                    e1 = u2 * u3 - n1; e2 = u3 * u1 - n2; e3 = u1 * u2 - n3
                    T0 = [u1 * z[0] + u2 * z[1] + u3 * z[2] for z in X0]      # Tx0r,Tx0i,Ty0r,Ty0i
                    S0 = [e1 * z[0] + e2 * z[1] + e3 * z[2] for z in X0]      # TTx1r,TTx1i,TTy1r,TTy1i
                    dmin, okarr = tab[(b, c)]
                    lst.append((u1, u2, u3, b, c, d0, dmin, okarr, T0, S0))
                plists[(n1, n2, n3)] = lst

    hist = {key: {} for key in coeff_dict}
    buf = {}
    nbuf = [0]
    def flush():
        for bc, parts in buf.items():
            rec = np.empty(sum(p[0].size for p in parts), dtype=[('d', 'i8'), ('r', 'i8'), ('i', 'i8')])
            rec['d'] = np.concatenate([p[0] for p in parts])
            rec['r'] = np.concatenate([p[1] for p in parts])
            rec['i'] = np.concatenate([p[2] for p in parts])
            uniq, cnt = np.unique(rec, return_counts=True)
            for dd, rr, ii, k in zip(uniq['d'].tolist(), uniq['r'].tolist(), uniq['i'].tolist(), cnt.tolist()):
                h = hist[(bc[0], bc[1], dd)]
                kk = (rr, ii)
                h[kk] = h.get(kk, 0) + k
        buf.clear()
        nbuf[0] = 0
    for n1 in range(n // 2 + 1):
        for v1 in SH[n1]:
            M1 = np.tensordot(v1, T3, axes=(0, 0))                    # sum_j v1[j] T[j]
            a1 = [int(v1 @ q) for q in A_Q3]
            w4 = [m @ v1 for m in A_TV4]                              # (TV4) v1
            r5 = [v1 @ m for m in A_TV5]                              # v1 (TV5)
            for n2 in range((n - 2 * n1) // 2 + 1):
                S2 = SH[n2]
                if S2.shape[0] == 0:
                    continue
                a2all = [S2 @ q for q in A_Q4]
                for n3 in range((n - 2 * n1 - 2 * n2) // 2 + 1):
                    plist = plists[(n1, n2, n3)]
                    S3 = SH[n3]
                    m3 = S3.shape[0]
                    if not plist or m3 == 0:
                        continue
                    S3T = S3.T
                    a3 = [S3 @ q for q in A_Q5]
                    t4 = [S3 @ w for w in w4]
                    step = max(1, CHUNK // m3)
                    for s in range(0, S2.shape[0], step):
                        S2c = S2[s:s + step]
                        Dint = (S2c @ M1) @ S3T
                        A3 = None
                        for (u1, u2, u3, b, c, d0, dmin, okarr, T0, S0) in plist:
                            idx = Dint + (d0 - dmin)
                            ok = (idx >= 0) & (idx < okarr.size)
                            ok &= okarr[np.clip(idx, 0, okarr.size - 1)]
                            i2, i3 = np.nonzero(ok)
                            if i2.size == 0:
                                continue
                            if A3 is None:
                                A3 = [(S2c @ m) @ S3T for m in A_TV3]
                                t5 = [S2c @ r for r in r5]
                                a2 = [q[s:s + step] for q in a2all]
                            Tv = []; Sv = []
                            for k in range(4):                        # xr, xi, yr, yi
                                q2 = a2[k][i2]; q3 = a3[k][i3]
                                Tv.append(T0[k] + a1[k] + q2 + q3)
                                Sv.append(S0[k] - (u1 * a1[k] + u2 * q2 + u3 * q3)
                                          + A3[k][i2, i3] + t4[k][i3] + t5[k][i2])
                            mx = max(int(np.abs(z).max()) for z in Tv + Sv)
                            if mx >= LIMIT:
                                raise OverflowError("intermediate value %d too large for int64 arithmetic" % mx)
                            Txr, Txi, Tyr, Tyi = Tv
                            Tsxr, Tsxi, Tsyr, Tsyi = Sv
                            valr = Txr * Tsyr - Txi * Tsyi - Tyr * Tsxr + Tyi * Tsxi
                            vali = Txr * Tsyi + Txi * Tsyr - Tyr * Tsxi - Tyi * Tsxr
                            buf.setdefault((b, c), []).append((idx[i2, i3] + dmin, valr, vali))
                            nbuf[0] += i2.size
                    if nbuf[0] > FLUSH:
                        flush()
    flush()
    print("distinct (key,val):", sum(len(h) for h in hist.values()), " hits:", sum(sum(h.values()) for h in hist.values()))
    Dsq = ZZ(D) ** 2
    tgen = K.gen()
    for key, h in hist.items():
        if h:
            vals = [((ZZ(r) + ZZ(i) * tgen) / Dsq, cnt) for (r, i), cnt in h.items()]
            coeff_dict[key] = vector([sum(cnt * val ** m for val, cnt in vals) for m in m_list])
    return coeff_dict

def G2_FC_dict_I_v6(n, m_list, x, y):
    import math
    from operator import mul
    L = len(m_list)
    coeff_dict = initialize_dict4(n, L)
    n = int(n)
    allK = [K(e) for e in list(x[0:3]) + list(x[3]) + list(x[4]) + list(x[5])
            + list(y[0:3]) + list(y[3]) + list(y[4]) + list(y[5])]
    D = ZZ(1)
    for e in allK:
        for q in e.list():
            D = lcm(D, QQ(q).denominator())
    D = int(D)
    def gi(e):
        a, b = K(e).list()
        return (int(QQ(a) * D), int(QQ(b) * D))
    x0 = [gi(x[k]) for k in range(3)]
    y0 = [gi(y[k]) for k in range(3)]
    x3 = [gi(e) for e in x[3]]; x4 = [gi(e) for e in x[4]]; x5 = [gi(e) for e in x[5]]
    y3 = [gi(e) for e in y[3]]; y4 = [gi(e) for e in y[4]]; y5 = [gi(e) for e in y[5]]
    T = [[[int(ZZ(t3_cox_trilinear2[j][a, b])) for b in range(8)] for a in range(8)] for j in range(8)]
    G = [[int(Q_E8_gram[a, b]) for b in range(8)] for a in range(8)]
    Q_E8 = QuadraticForm(ZZ, Q_E8_gram)
    short_vecs = Q_E8.short_vector_list_up_to_length(floor(n / 2) + 1, up_to_sign_flag=False)
    sv = [[tuple(int(c) for c in v) for v in shell] for shell in short_vecs]
    def dot(u, w):
        return sum(map(mul, u, w))
    def transpose(M):
        return [list(col) for col in zip(*M)]
    def split(vec):                       # list of (re,im) -> (list of re, list of im)
        return [p[0] for p in vec], [p[1] for p in vec]
    def tv(vec):                          # sum_j vec[j]*T[j]  (8x8 ints)
        return [[sum(vec[j] * T[j][a][b] for j in range(8)) for b in range(8)] for a in range(8)]
    def Gmul(vec):
        return [dot(G[a], vec) for a in range(8)]
    Tcols = [[[T[j][a][b] for j in range(8)] for b in range(8)] for a in range(8)]

    x0r, x0i = split(x0); y0r, y0i = split(y0)
    x3r, x3i = split(x3); x4r, x4i = split(x4); x5r, x5i = split(x5)
    y3r, y3i = split(y3); y4r, y4i = split(y4); y5r, y5i = split(y5)
    Qx3r, Qx3i, Qx4r, Qx4i, Qx5r, Qx5i = [Gmul(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    Qy3r, Qy3i, Qy4r, Qy4i, Qy5r, Qy5i = [Gmul(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3r, TVx3i, TVx4r, TVx4i, TVx5r, TVx5i = [tv(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    TVy3r, TVy3i, TVy4r, TVy4i, TVy5r, TVy5i = [tv(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3rT, TVx3iT, TVx5rT, TVx5iT = [transpose(M) for M in (TVx3r, TVx3i, TVx5r, TVx5i)]
    TVy3rT, TVy3iT, TVy5rT, TVy5iT = [transpose(M) for M in (TVy3r, TVy3i, TVy5r, TVy5i)]

    import numpy as np
    I64 = np.int64
    LIMIT = 1 << 30                        # |T| values must stay below this so val fits in int64
    CHUNK = 1000000                        # max size of the (v2 x v3) grid handled at once
    FLUSH = 2000000                        # flush the hit buffers after this many hits

    def arr(M):
        return np.array(M, dtype=I64)
    SH = [np.array(shell, dtype=I64).reshape(-1, 8) for shell in sv]
    T3 = arr(T)
    A_TV3 = [arr(TVx3r), arr(TVx3i), arr(TVy3r), arr(TVy3i)]
    A_TV4 = [arr(TVx4r), arr(TVx4i), arr(TVy4r), arr(TVy4i)]
    A_TV5 = [arr(TVx5r), arr(TVx5i), arr(TVy5r), arr(TVy5i)]
    A_Q3 = [arr(Qx3r), arr(Qx3i), arr(Qy3r), arr(Qy3i)]
    A_Q4 = [arr(Qx4r), arr(Qx4i), arr(Qy4r), arr(Qy4i)]
    A_Q5 = [arr(Qx5r), arr(Qx5i), arr(Qy5r), arr(Qy5i)]
    X0 = [x0r, x0i, y0r, y0i]              # each a list of 3 ints

    # allowed keys: (b,c) -> (dmin, boolean array indexed by d - dmin)
    tab = {}
    for (b, c, d) in coeff_dict:
        tab.setdefault((int(b), int(c)), []).append(int(d))
    for bc in list(tab):
        ds = tab[bc]; dmin = min(ds)
        a = np.zeros(max(ds) - dmin + 1, dtype=bool)
        for d in ds:
            a[d - dmin] = True
        tab[bc] = (dmin, a)

    # u-points for each (n1,n2,n3): only those whose (b,c) can occur, with all v-independent data
    ucache = {}
    def upoints(R):
        if R not in ucache:
            t = math.isqrt(R); pts = []
            for u1 in range(-t, t + 1):
                for u2 in range(-t, t + 1):
                    for b in (0, 1):
                        u3 = b - u1 - u2
                        if u1 * u1 + u2 * u2 + u3 * u3 <= R:
                            pts.append((u1, u2, u3))
            ucache[R] = pts
        return ucache[R]
    plists = {}
    for n1 in range(n // 2 + 1):
        for n2 in range((n - 2 * n1) // 2 + 1):
            for n3 in range((n - 2 * n1 - 2 * n2) // 2 + 1):
                N = n1 + n2 + n3
                lst = []
                for (u1, u2, u3) in upoints(n - 2 * N):
                    b = u1 + u2 + u3
                    c = u2 * u3 + u3 * u1 + u1 * u2 - N
                    if (b, c) not in tab:
                        continue
                    d0 = u1 * u2 * u3 - u1 * n1 - u2 * n2 - u3 * n3
                    e1 = u2 * u3 - n1; e2 = u3 * u1 - n2; e3 = u1 * u2 - n3
                    T0 = [u1 * z[0] + u2 * z[1] + u3 * z[2] for z in X0]      # Tx0r,Tx0i,Ty0r,Ty0i
                    S0 = [e1 * z[0] + e2 * z[1] + e3 * z[2] for z in X0]      # TTx1r,TTx1i,TTy1r,TTy1i
                    dmin, okarr = tab[(b, c)]
                    lst.append((u1, u2, u3, b, c, d0, dmin, okarr, T0, S0))
                plists[(n1, n2, n3)] = lst

    hist = {key: {} for key in coeff_dict}
    buf = {}
    nbuf = [0]
    def flush():
        for bc, parts in buf.items():
            d = np.concatenate([p[0] for p in parts])
            r = np.concatenate([p[1] for p in parts])
            i = np.concatenate([p[2] for p in parts])
            dmn = int(d.min()); rmn = int(r.min()); imn = int(i.min())
            Rd = int(d.max()) - dmn + 1; Rr = int(r.max()) - rmn + 1; Ri = int(i.max()) - imn + 1
            if Rd * Rr * Ri < (1 << 62):
                # pack (d, re, im) into ONE int64 and count with a fast integer sort
                code = ((d - dmn) * Rr + (r - rmn)) * Ri + (i - imn)
                uc, cnt = np.unique(code, return_counts=True)
                ii = uc % Ri; rest = uc // Ri
                rr = rest % Rr; dd = rest // Rr
                rows = zip((dd + dmn).tolist(), (rr + rmn).tolist(), (ii + imn).tolist(), cnt.tolist())
            else:
                rec = np.empty(d.size, dtype=[('d', 'i8'), ('r', 'i8'), ('i', 'i8')])
                rec['d'] = d; rec['r'] = r; rec['i'] = i
                uniq, cnt = np.unique(rec, return_counts=True)
                rows = zip(uniq['d'].tolist(), uniq['r'].tolist(), uniq['i'].tolist(), cnt.tolist())
            for dd_, rr_, ii_, k in rows:
                h = hist[(bc[0], bc[1], dd_)]
                kk = (rr_, ii_)
                h[kk] = h.get(kk, 0) + k
        buf.clear()
        nbuf[0] = 0
    for n1 in range(n // 2 + 1):
        for v1 in SH[n1]:
            M1 = np.tensordot(v1, T3, axes=(0, 0))                    # sum_j v1[j] T[j]
            a1 = [int(v1 @ q) for q in A_Q3]
            w4 = [m @ v1 for m in A_TV4]                              # (TV4) v1
            r5 = [v1 @ m for m in A_TV5]                              # v1 (TV5)
            for n2 in range((n - 2 * n1) // 2 + 1):
                S2 = SH[n2]
                if S2.shape[0] == 0:
                    continue
                a2all = [S2 @ q for q in A_Q4]
                for n3 in range((n - 2 * n1 - 2 * n2) // 2 + 1):
                    plist = plists[(n1, n2, n3)]
                    S3 = SH[n3]
                    m3 = S3.shape[0]
                    if not plist or m3 == 0:
                        continue
                    S3T = S3.T
                    a3 = [S3 @ q for q in A_Q5]
                    t4 = [S3 @ w for w in w4]
                    step = max(1, CHUNK // m3)
                    for s in range(0, S2.shape[0], step):
                        S2c = S2[s:s + step]
                        Dint = (S2c @ M1) @ S3T
                        A3 = None
                        for (u1, u2, u3, b, c, d0, dmin, okarr, T0, S0) in plist:
                            idx = Dint + (d0 - dmin)
                            ok = (idx >= 0) & (idx < okarr.size)
                            ok &= okarr[np.clip(idx, 0, okarr.size - 1)]
                            i2, i3 = np.nonzero(ok)
                            if i2.size == 0:
                                continue
                            if A3 is None:
                                A3 = [(S2c @ m) @ S3T for m in A_TV3]
                                t5 = [S2c @ r for r in r5]
                                a2 = [q[s:s + step] for q in a2all]
                            Tv = []; Sv = []
                            for k in range(4):                        # xr, xi, yr, yi
                                q2 = a2[k][i2]; q3 = a3[k][i3]
                                Tv.append(T0[k] + a1[k] + q2 + q3)
                                Sv.append(S0[k] - (u1 * a1[k] + u2 * q2 + u3 * q3)
                                          + A3[k][i2, i3] + t4[k][i3] + t5[k][i2])
                            mx = max(int(np.abs(z).max()) for z in Tv + Sv)
                            if mx >= LIMIT:
                                raise OverflowError("intermediate value %d too large for int64 arithmetic" % mx)
                            Txr, Txi, Tyr, Tyi = Tv
                            Tsxr, Tsxi, Tsyr, Tsyi = Sv
                            valr = Txr * Tsyr - Txi * Tsyi - Tyr * Tsxr + Tyi * Tsxi
                            vali = Txr * Tsyi + Txi * Tsyr - Tyr * Tsxi - Tyi * Tsxr
                            buf.setdefault((b, c), []).append((idx[i2, i3] + dmin, valr, vali))
                            nbuf[0] += i2.size
                    if nbuf[0] > FLUSH:
                        flush()
    flush()
    Dsq = ZZ(D) ** 2
    tgen = K.gen()
    for key, h in hist.items():
        if h:
            vals = [((ZZ(r) + ZZ(i) * tgen) / Dsq, cnt) for (r, i), cnt in h.items()]
            coeff_dict[key] = vector([sum(cnt * val ** m for val, cnt in vals) for m in m_list])
    return coeff_dict

def G2_FC_dict_I_v7(n, m_list, x, y, nproc=None):
    import math
    from operator import mul
    L = len(m_list)
    coeff_dict = initialize_dict4(n, L)
    n = int(n)
    allK = [K(e) for e in list(x[0:3]) + list(x[3]) + list(x[4]) + list(x[5])
            + list(y[0:3]) + list(y[3]) + list(y[4]) + list(y[5])]
    D = ZZ(1)
    for e in allK:
        for q in e.list():
            D = lcm(D, QQ(q).denominator())
    D = int(D)
    def gi(e):
        a, b = K(e).list()
        return (int(QQ(a) * D), int(QQ(b) * D))
    x0 = [gi(x[k]) for k in range(3)]
    y0 = [gi(y[k]) for k in range(3)]
    x3 = [gi(e) for e in x[3]]; x4 = [gi(e) for e in x[4]]; x5 = [gi(e) for e in x[5]]
    y3 = [gi(e) for e in y[3]]; y4 = [gi(e) for e in y[4]]; y5 = [gi(e) for e in y[5]]
    T = [[[int(ZZ(t3_cox_trilinear2[j][a, b])) for b in range(8)] for a in range(8)] for j in range(8)]
    G = [[int(Q_E8_gram[a, b]) for b in range(8)] for a in range(8)]
    Q_E8 = QuadraticForm(ZZ, Q_E8_gram)
    short_vecs = Q_E8.short_vector_list_up_to_length(floor(n / 2) + 1, up_to_sign_flag=False)
    sv = [[tuple(int(c) for c in v) for v in shell] for shell in short_vecs]
    def dot(u, w):
        return sum(map(mul, u, w))
    def transpose(M):
        return [list(col) for col in zip(*M)]
    def split(vec):                       # list of (re,im) -> (list of re, list of im)
        return [p[0] for p in vec], [p[1] for p in vec]
    def tv(vec):                          # sum_j vec[j]*T[j]  (8x8 ints)
        return [[sum(vec[j] * T[j][a][b] for j in range(8)) for b in range(8)] for a in range(8)]
    def Gmul(vec):
        return [dot(G[a], vec) for a in range(8)]
    Tcols = [[[T[j][a][b] for j in range(8)] for b in range(8)] for a in range(8)]

    x0r, x0i = split(x0); y0r, y0i = split(y0)
    x3r, x3i = split(x3); x4r, x4i = split(x4); x5r, x5i = split(x5)
    y3r, y3i = split(y3); y4r, y4i = split(y4); y5r, y5i = split(y5)
    Qx3r, Qx3i, Qx4r, Qx4i, Qx5r, Qx5i = [Gmul(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    Qy3r, Qy3i, Qy4r, Qy4i, Qy5r, Qy5i = [Gmul(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3r, TVx3i, TVx4r, TVx4i, TVx5r, TVx5i = [tv(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    TVy3r, TVy3i, TVy4r, TVy4i, TVy5r, TVy5i = [tv(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3rT, TVx3iT, TVx5rT, TVx5iT = [transpose(M) for M in (TVx3r, TVx3i, TVx5r, TVx5i)]
    TVy3rT, TVy3iT, TVy5rT, TVy5iT = [transpose(M) for M in (TVy3r, TVy3i, TVy5r, TVy5i)]

    import numpy as np
    I64 = np.int64
    LIMIT = 1 << 30                        # |T| values must stay below this so val fits in int64
    CHUNK = 1000000                        # max size of the (v2 x v3) grid handled at once
    FLUSH = 2000000                        # flush the hit buffers after this many hits

    def arr(M):
        return np.array(M, dtype=I64)
    SH = [np.array(shell, dtype=I64).reshape(-1, 8) for shell in sv]
    T3 = arr(T)
    A_TV3 = [arr(TVx3r), arr(TVx3i), arr(TVy3r), arr(TVy3i)]
    A_TV4 = [arr(TVx4r), arr(TVx4i), arr(TVy4r), arr(TVy4i)]
    A_TV5 = [arr(TVx5r), arr(TVx5i), arr(TVy5r), arr(TVy5i)]
    A_Q3 = [arr(Qx3r), arr(Qx3i), arr(Qy3r), arr(Qy3i)]
    A_Q4 = [arr(Qx4r), arr(Qx4i), arr(Qy4r), arr(Qy4i)]
    A_Q5 = [arr(Qx5r), arr(Qx5i), arr(Qy5r), arr(Qy5i)]
    X0 = [x0r, x0i, y0r, y0i]              # each a list of 3 ints

    # allowed keys: (b,c) -> (dmin, boolean array indexed by d - dmin)
    tab = {}
    for (b, c, d) in coeff_dict:
        tab.setdefault((int(b), int(c)), []).append(int(d))
    for bc in list(tab):
        ds = tab[bc]; dmin = min(ds)
        a = np.zeros(max(ds) - dmin + 1, dtype=bool)
        for d in ds:
            a[d - dmin] = True
        tab[bc] = (dmin, a)

    # u-points for each (n1,n2,n3): only those whose (b,c) can occur, with all v-independent data
    ucache = {}
    def upoints(R):
        if R not in ucache:
            t = math.isqrt(R); pts = []
            for u1 in range(-t, t + 1):
                for u2 in range(-t, t + 1):
                    for b in (0, 1):
                        u3 = b - u1 - u2
                        if u1 * u1 + u2 * u2 + u3 * u3 <= R:
                            pts.append((u1, u2, u3))
            ucache[R] = pts
        return ucache[R]
    plists = {}
    for n1 in range(n // 2 + 1):
        for n2 in range((n - 2 * n1) // 2 + 1):
            for n3 in range((n - 2 * n1 - 2 * n2) // 2 + 1):
                N = n1 + n2 + n3
                lst = []
                for (u1, u2, u3) in upoints(n - 2 * N):
                    b = u1 + u2 + u3
                    c = u2 * u3 + u3 * u1 + u1 * u2 - N
                    if (b, c) not in tab:
                        continue
                    d0 = u1 * u2 * u3 - u1 * n1 - u2 * n2 - u3 * n3
                    e1 = u2 * u3 - n1; e2 = u3 * u1 - n2; e3 = u1 * u2 - n3
                    T0 = [u1 * z[0] + u2 * z[1] + u3 * z[2] for z in X0]      # Tx0r,Tx0i,Ty0r,Ty0i
                    S0 = [e1 * z[0] + e2 * z[1] + e3 * z[2] for z in X0]      # TTx1r,TTx1i,TTy1r,TTy1i
                    dmin, okarr = tab[(b, c)]
                    lst.append((u1, u2, u3, b, c, d0, dmin, okarr, T0, S0))
                plists[(n1, n2, n3)] = lst

    def run_tasks(groups):
        hist = {(int(k[0]), int(k[1]), int(k[2])): {} for k in coeff_dict}
        buf = {}
        nbuf = [0]
        def flush():
            for bc, parts in buf.items():
                d = np.concatenate([p[0] for p in parts])
                r = np.concatenate([p[1] for p in parts])
                i = np.concatenate([p[2] for p in parts])
                dmn = int(d.min()); rmn = int(r.min()); imn = int(i.min())
                Rd = int(d.max()) - dmn + 1; Rr = int(r.max()) - rmn + 1; Ri = int(i.max()) - imn + 1
                if Rd * Rr * Ri < (1 << 62):
                    # pack (d, re, im) into ONE int64 and count with a fast integer sort
                    code = ((d - dmn) * Rr + (r - rmn)) * Ri + (i - imn)
                    uc, cnt = np.unique(code, return_counts=True)
                    ii = uc % Ri; rest = uc // Ri
                    rr = rest % Rr; dd = rest // Rr
                    rows = zip((dd + dmn).tolist(), (rr + rmn).tolist(), (ii + imn).tolist(), cnt.tolist())
                else:
                    rec = np.empty(d.size, dtype=[('d', 'i8'), ('r', 'i8'), ('i', 'i8')])
                    rec['d'] = d; rec['r'] = r; rec['i'] = i
                    uniq, cnt = np.unique(rec, return_counts=True)
                    rows = zip(uniq['d'].tolist(), uniq['r'].tolist(), uniq['i'].tolist(), cnt.tolist())
                for dd_, rr_, ii_, k in rows:
                    h = hist[(bc[0], bc[1], dd_)]
                    kk = (rr_, ii_)
                    h[kk] = h.get(kk, 0) + k
            buf.clear()
            nbuf[0] = 0
        for n1 in sorted(groups):
            for iv in groups[n1]:
                v1 = SH[n1][iv]
                M1 = np.tensordot(v1, T3, axes=(0, 0))                    # sum_j v1[j] T[j]
                a1 = [int(v1 @ q) for q in A_Q3]
                w4 = [m @ v1 for m in A_TV4]                              # (TV4) v1
                r5 = [v1 @ m for m in A_TV5]                              # v1 (TV5)
                for n2 in range((n - 2 * n1) // 2 + 1):
                    S2 = SH[n2]
                    if S2.shape[0] == 0:
                        continue
                    a2all = [S2 @ q for q in A_Q4]
                    for n3 in range((n - 2 * n1 - 2 * n2) // 2 + 1):
                        plist = plists[(n1, n2, n3)]
                        S3 = SH[n3]
                        m3 = S3.shape[0]
                        if not plist or m3 == 0:
                            continue
                        S3T = S3.T
                        a3 = [S3 @ q for q in A_Q5]
                        t4 = [S3 @ w for w in w4]
                        step = max(1, CHUNK // m3)
                        for s in range(0, S2.shape[0], step):
                            S2c = S2[s:s + step]
                            Dint = (S2c @ M1) @ S3T
                            A3 = None
                            for (u1, u2, u3, b, c, d0, dmin, okarr, T0, S0) in plist:
                                idx = Dint + (d0 - dmin)
                                ok = (idx >= 0) & (idx < okarr.size)
                                ok &= okarr[np.clip(idx, 0, okarr.size - 1)]
                                i2, i3 = np.nonzero(ok)
                                if i2.size == 0:
                                    continue
                                if A3 is None:
                                    A3 = [(S2c @ m) @ S3T for m in A_TV3]
                                    t5 = [S2c @ r for r in r5]
                                    a2 = [q[s:s + step] for q in a2all]
                                Tv = []; Sv = []
                                for k in range(4):                        # xr, xi, yr, yi
                                    q2 = a2[k][i2]; q3 = a3[k][i3]
                                    Tv.append(T0[k] + a1[k] + q2 + q3)
                                    Sv.append(S0[k] - (u1 * a1[k] + u2 * q2 + u3 * q3)
                                              + A3[k][i2, i3] + t4[k][i3] + t5[k][i2])
                                mx = max(int(np.abs(z).max()) for z in Tv + Sv)
                                if mx >= LIMIT:
                                    raise OverflowError("intermediate value %d too large for int64 arithmetic" % mx)
                                Txr, Txi, Tyr, Tyi = Tv
                                Tsxr, Tsxi, Tsyr, Tsyi = Sv
                                valr = Txr * Tsyr - Txi * Tsyi - Tyr * Tsxr + Tyi * Tsxi
                                vali = Txr * Tsyi + Txi * Tsyr - Tyr * Tsxi - Tyi * Tsxr
                                buf.setdefault((b, c), []).append((idx[i2, i3] + dmin, valr, vali))
                                nbuf[0] += i2.size
                        if nbuf[0] > FLUSH:
                            flush()
        flush()
        return hist
    import os
    if nproc is None:
        nproc = os.cpu_count() or 1
    nproc = max(1, int(nproc))
    pairs = [(n1, iv) for n1 in range(n // 2 + 1) for iv in range(SH[n1].shape[0])]
    def make_groups(sub):
        g = {}
        for (n1, iv) in sub:
            g.setdefault(n1, []).append(iv)
        return g
    if nproc == 1 or len(pairs) < 2 * nproc:
        hist = run_tasks(make_groups(pairs))
    else:
        import multiprocessing, traceback
        ctx = multiprocessing.get_context("fork")    # children inherit all data; nothing is pickled in
        q = ctx.Queue()
        def worker(k):
            try:
                q.put((k, run_tasks(make_groups(pairs[k::nproc])), None))
            except BaseException:
                q.put((k, None, traceback.format_exc()))
        procs = [ctx.Process(target=worker, args=(k,)) for k in range(nproc)]
        for p in procs:
            p.start()
        hist = {(int(k[0]), int(k[1]), int(k[2])): {} for k in coeff_dict}
        err = None
        for _ in range(nproc):                         # read results BEFORE joining
            k, h, e = q.get()
            if e is not None:
                err = e
                continue
            for key, hh in h.items():
                tgt = hist[key]
                for kk, cnt in hh.items():
                    tgt[kk] = tgt.get(kk, 0) + cnt
        for p in procs:
            p.join()
        if err is not None:
            raise RuntimeError("a worker process failed:\n" + err)
    Dsq = ZZ(D) ** 2
    tgen = K.gen()
    for key, h in hist.items():
        if h:
            vals = [((ZZ(r) + ZZ(i) * tgen) / Dsq, cnt) for (r, i), cnt in h.items()]
            coeff_dict[key] = vector([sum(cnt * val ** m for val, cnt in vals) for m in m_list])
    return coeff_dict


def G2_FC_dict_I_v8(n, m_list, x, y, nproc=None):
    import math
    from operator import mul
    L = len(m_list)
    coeff_dict = initialize_dict4(n, L)
    n = int(n)
    allK = [K(e) for e in list(x[0:3]) + list(x[3]) + list(x[4]) + list(x[5])
            + list(y[0:3]) + list(y[3]) + list(y[4]) + list(y[5])]
    D = ZZ(1)
    for e in allK:
        for q in e.list():
            D = lcm(D, QQ(q).denominator())
    D = int(D)
    def gi(e):
        a, b = K(e).list()
        return (int(QQ(a) * D), int(QQ(b) * D))
    x0 = [gi(x[k]) for k in range(3)]
    y0 = [gi(y[k]) for k in range(3)]
    x3 = [gi(e) for e in x[3]]; x4 = [gi(e) for e in x[4]]; x5 = [gi(e) for e in x[5]]
    y3 = [gi(e) for e in y[3]]; y4 = [gi(e) for e in y[4]]; y5 = [gi(e) for e in y[5]]
    T = [[[int(ZZ(t3_cox_trilinear2[j][a, b])) for b in range(8)] for a in range(8)] for j in range(8)]
    G = [[int(Q_E8_gram[a, b]) for b in range(8)] for a in range(8)]
    Q_E8 = QuadraticForm(ZZ, Q_E8_gram)
    short_vecs = Q_E8.short_vector_list_up_to_length(floor(n / 2) + 1, up_to_sign_flag=False)
    sv = [[tuple(int(c) for c in v) for v in shell] for shell in short_vecs]
    def dot(u, w):
        return sum(map(mul, u, w))
    def transpose(M):
        return [list(col) for col in zip(*M)]
    def split(vec):                       # list of (re,im) -> (list of re, list of im)
        return [p[0] for p in vec], [p[1] for p in vec]
    def tv(vec):                          # sum_j vec[j]*T[j]  (8x8 ints)
        return [[sum(vec[j] * T[j][a][b] for j in range(8)) for b in range(8)] for a in range(8)]
    def Gmul(vec):
        return [dot(G[a], vec) for a in range(8)]
    Tcols = [[[T[j][a][b] for j in range(8)] for b in range(8)] for a in range(8)]

    x0r, x0i = split(x0); y0r, y0i = split(y0)
    x3r, x3i = split(x3); x4r, x4i = split(x4); x5r, x5i = split(x5)
    y3r, y3i = split(y3); y4r, y4i = split(y4); y5r, y5i = split(y5)
    Qx3r, Qx3i, Qx4r, Qx4i, Qx5r, Qx5i = [Gmul(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    Qy3r, Qy3i, Qy4r, Qy4i, Qy5r, Qy5i = [Gmul(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3r, TVx3i, TVx4r, TVx4i, TVx5r, TVx5i = [tv(v) for v in (x3r, x3i, x4r, x4i, x5r, x5i)]
    TVy3r, TVy3i, TVy4r, TVy4i, TVy5r, TVy5i = [tv(v) for v in (y3r, y3i, y4r, y4i, y5r, y5i)]
    TVx3rT, TVx3iT, TVx5rT, TVx5iT = [transpose(M) for M in (TVx3r, TVx3i, TVx5r, TVx5i)]
    TVy3rT, TVy3iT, TVy5rT, TVy5iT = [transpose(M) for M in (TVy3r, TVy3i, TVy5r, TVy5i)]
    import numpy as np
    I64 = np.int64
    def arr(M):
        return np.ascontiguousarray(np.array(M, dtype=I64))
    SHl = [np.array(shell, dtype=I64).reshape(-1, 8) for shell in sv]
    shsize = np.array([s_.shape[0] for s_ in SHl], dtype=I64)
    shoff = np.concatenate([[0], np.cumsum(shsize)[:-1]]).astype(I64)
    SHall = np.ascontiguousarray(np.concatenate(SHl, axis=0))
    T3 = arr(T)
    TV3 = arr([TVx3r, TVx3i, TVy3r, TVy3i])
    TV4 = arr([TVx4r, TVx4i, TVy4r, TVy4i])
    TV5 = arr([TVx5r, TVx5i, TVy5r, TVy5i])
    Q3 = arr([Qx3r, Qx3i, Qy3r, Qy3i])
    Q4 = arr([Qx4r, Qx4i, Qy4r, Qy4i])
    Q5 = arr([Qx5r, Qx5i, Qy5r, Qy5i])
    X0 = [x0r, x0i, y0r, y0i]

    # key ids; for every (b,c): which d are allowed, as a table d - dmin -> key id (or -1)
    keylist = [(int(k_[0]), int(k_[1]), int(k_[2])) for k_ in coeff_dict]
    bc_ds = {}
    for kid_, (b_, c_, d_) in enumerate(keylist):
        bc_ds.setdefault((b_, c_), []).append((d_, kid_))
    okinfo = {}; okparts = []; pos = 0
    for bc_, lst_ in bc_ds.items():
        dmin_ = min(d_ for d_, _ in lst_); dmax_ = max(d_ for d_, _ in lst_)
        seg = np.full(dmax_ - dmin_ + 1, -1, dtype=np.int32)
        for d_, kid_ in lst_:
            seg[d_ - dmin_] = kid_
        okinfo[bc_] = (pos, dmin_, seg.size)
        okparts.append(seg); pos += seg.size
    okkid = np.ascontiguousarray(np.concatenate(okparts))

    # u-points of each (n1,n2,n3), keeping only those whose (b,c) can occur
    H = n // 2 + 1
    ucache = {}
    def upoints(R):
        if R not in ucache:
            t_ = math.isqrt(R); pts = []
            for u1 in range(-t_, t_ + 1):
                for u2 in range(-t_, t_ + 1):
                    for b in (0, 1):
                        u3 = b - u1 - u2
                        if u1 * u1 + u2 * u2 + u3 * u3 <= R:
                            pts.append((u1, u2, u3))
            ucache[R] = pts
        return ucache[R]
    pstart = np.zeros(H ** 3, dtype=I64); pcount = np.zeros(H ** 3, dtype=I64)
    L_u1 = []; L_u2 = []; L_u3 = []; L_dd0 = []; L_off = []; L_sz = []; L_T0 = []; L_S0 = []
    for n1 in range(H):
        for n2 in range((n - 2 * n1) // 2 + 1):
            for n3 in range((n - 2 * n1 - 2 * n2) // 2 + 1):
                N = n1 + n2 + n3
                tid = (n1 * H + n2) * H + n3
                pstart[tid] = len(L_u1)
                cnt_ = 0
                for (u1, u2, u3) in upoints(n - 2 * N):
                    b = u1 + u2 + u3
                    c = u2 * u3 + u3 * u1 + u1 * u2 - N
                    if (b, c) not in okinfo:
                        continue
                    ooff_, dmin_, osz_ = okinfo[(b, c)]
                    d0 = u1 * u2 * u3 - u1 * n1 - u2 * n2 - u3 * n3
                    e1 = u2 * u3 - n1; e2 = u3 * u1 - n2; e3 = u1 * u2 - n3
                    L_u1.append(u1); L_u2.append(u2); L_u3.append(u3)
                    L_dd0.append(d0 - dmin_); L_off.append(ooff_); L_sz.append(osz_)
                    L_T0.append([u1 * z[0] + u2 * z[1] + u3 * z[2] for z in X0])
                    L_S0.append([e1 * z[0] + e2 * z[1] + e3 * z[2] for z in X0])
                    cnt_ += 1
                pcount[tid] = cnt_
    if not L_u1:
        L_T0 = [[0, 0, 0, 0]]; L_S0 = [[0, 0, 0, 0]]; L_u1 = [0]; L_u2 = [0]; L_u3 = [0]; L_dd0 = [0]; L_off = [0]; L_sz = [0]
    kern = G2Kernel(n, SHall, shoff, shsize, T3, TV3, TV4, TV5, Q3, Q4, Q5,
                    pstart, pcount, arr(L_u1), arr(L_u2), arr(L_u3), arr(L_dd0), arr(L_off), arr(L_sz),
                    arr(L_T0), arr(L_S0), okkid)
    import os
    if nproc is None:
        nproc = os.cpu_count() or 1
    nproc = max(1, int(nproc))
    pairs = [(n1, iv) for n1 in range(H) for iv in range(int(shsize[n1]))]
    def run_tasks(sub):
        for (n1, iv) in sub:
            kern.run_v1(n1, iv)
        return kern.export()
    results = []
    if nproc == 1 or len(pairs) < 2 * nproc:
        results.append(run_tasks(pairs))
    else:
        import multiprocessing, traceback
        ctx = multiprocessing.get_context("fork")
        q = ctx.Queue()
        def worker(k):
            try:
                q.put((k, run_tasks(pairs[k::nproc]), None))
            except BaseException:
                q.put((k, None, traceback.format_exc()))
        procs = [ctx.Process(target=worker, args=(k,)) for k in range(nproc)]
        for p in procs:
            p.start()
        err = None
        for _ in range(nproc):                     # read results BEFORE joining
            k, res, e = q.get()
            if e is not None:
                err = e
            else:
                results.append(res)
        for p in procs:
            p.join()
        if err is not None:
            raise RuntimeError("a worker process failed:\n" + err)
    hist = {kk_: {} for kk_ in keylist}
    for (kidA, reA, imA, cntA) in results:
        for a_, r_, i_, c_ in zip(kidA.tolist(), reA.tolist(), imA.tolist(), cntA.tolist()):
            h_ = hist[keylist[a_]]
            h_[(r_, i_)] = h_.get((r_, i_), 0) + c_
    Dsq = ZZ(D) ** 2
    tgen = K.gen()
    for key, h in hist.items():
        if h:
            vals = [((ZZ(r) + ZZ(i) * tgen) / Dsq, cnt) for (r, i), cnt in h.items()]
            coeff_dict[key] = vector([sum(cnt * val ** m for val, cnt in vals) for m in m_list])
    return coeff_dict

    
#QUADRATIC FORM (X,X)_E:
#this corresponds to the mathematics in section 4 of the paper ``Computation of Fourier coefficients of automorphic forms of type $G_2$"

#J_E_gram=[[jordan_pairing_E(TcoxK[j],TcoxK[k],-1) for k in range(27)] for j in range(27)] #takes a while to compute, so this is hard-coded in 

J_E_gram=[[4,2,2,1,-1,2,-1,1,-3,3,-1,0,-2,4,-2,0,-2,4,-2,0,-2,4,-2,0,-2,4,-2],[2,4,2,0,-2,4,-2,0,-2,4,-2,1,-1,2,-1,1,-3,3,-1,0,-2,4,-2,0,-2,4,-2],[2,2,4,0,-2,4,-2,0,-2,4,-2,0,-2,4,-2,0,-2,4,-2,1,-1,2,-1,1,-3,3,-1],
 [1,0,0,4,0,0,0,0,-2,0,0,-1,-1,1,1,-1,0,1,0,-1,0,1,-2,1,0,1,-1],[-1,-2,-2,0,5,-4,1,0,1,-2,1,0,0,0,0,0,2,-4,2,-1,0,-3,2,-1,2,-1,0],
 [2,4,4,0,-4,8,-4,0,-2,4,-2,1,-3,3,-1,1,-4,5,-2,1,0,3,-2,1,-4,5,-2],[-1,-2,-2,0,1,-4,5,-2,1,-2,1,-2,2,-2,0,1,2,-2,0,1,0,-1,0,-1,2,-3,2],
 [1,0,0,0,0,0,-2,4,-2,0,0,1,-1,1,-1,-1,0,1,0,-1,0,1,1,-1,0,1,-1],[-3,-2,-2,-2,1,-2,1,-2,5,-4,1,0,2,-4,2,0,2,-4,2,0,2,-4,2,0,2,-4,2],
 [3,4,4,0,-2,4,-2,0,-4,8,-4,1,-1,5,-3,1,-4,5,-2,1,-4,5,-2,1,-4,5,-2],[-1,-2,-2,0,1,-2,1,0,1,-4,5,-1,0,-2,2,-1,2,-2,0,0,2,-2,0,0,2,-2,0],
 [0,1,0,-1,0,1,-2,1,0,1,-1,4,0,0,0,0,-2,0,0,-1,-1,1,1,-1,0,1,0],[-2,-1,-2,-1,0,-3,2,-1,2,-1,0,0,5,-4,1,0,1,-2,1,0,0,0,0,0,2,-4,2],
 [4,2,4,1,0,3,-2,1,-4,5,-2,0,-4,8,-4,0,-2,4,-2,1,-3,3,-1,1,-4,5,-2],[-2,-1,-2,1,0,-1,0,-1,2,-3,2,0,1,-4,5,-2,1,-2,1,-2,2,-2,0,1,2,-2,0],
 [0,1,0,-1,0,1,1,-1,0,1,-1,0,0,0,-2,4,-2,0,0,1,-1,1,-1,-1,0,1,0],[-2,-3,-2,0,2,-4,2,0,2,-4,2,-2,1,-2,1,-2,5,-4,1,0,2,-4,2,0,2,-4,2],
 [4,3,4,1,-4,5,-2,1,-4,5,-2,0,-2,4,-2,0,-4,8,-4,1,-1,5,-3,1,-4,5,-2],[-2,-1,-2,0,2,-2,0,0,2,-2,0,0,1,-2,1,0,1,-4,5,-1,0,-2,2,-1,2,-2,0],
 [0,0,1,-1,-1,1,1,-1,0,1,0,-1,0,1,-2,1,0,1,-1,4,0,0,0,0,-2,0,0],[-2,-2,-1,0,0,0,0,0,2,-4,2,-1,0,-3,2,-1,2,-1,0,0,5,-4,1,0,1,-2,1],
 [4,4,2,1,-3,3,-1,1,-4,5,-2,1,0,3,-2,1,-4,5,-2,0,-4,8,-4,0,-2,4,-2],[-2,-2,-1,-2,2,-2,0,1,2,-2,0,1,0,-1,0,-1,2,-3,2,0,1,-4,5,-2,1,-2,1],
 [0,0,1,1,-1,1,-1,-1,0,1,0,-1,0,1,1,-1,0,1,-1,0,0,0,-2,4,-2,0,0],[-2,-2,-3,0,2,-4,2,0,2,-4,2,0,2,-4,2,0,2,-4,2,-2,1,-2,1,-2,5,-4,1],
 [4,4,3,1,-1,5,-3,1,-4,5,-2,1,-4,5,-2,1,-4,5,-2,0,-2,4,-2,0,-4,8,-4],[-2,-2,-1,-1,0,-2,2,-1,2,-2,0,0,2,-2,0,0,2,-2,0,0,1,-2,1,0,1,-4,5]]

J_E_gram_mat=matrix(J_E_gram)
J_E_gram_mat2=2*J_E_gram_mat
J_E_2=QuadraticForm(ZZ,J_E_gram_mat2)
Q_E8=QuadraticForm(ZZ,Q_E8_gram)

pair_E_sharp=vector([jordan_pairing(E_oct_sharp,TcoxK[j],-1) for j in range(27)])
    
def vec_list_to_dict2(list_of_vecs):
    splitting_dict={}
    for vec in list_of_vecs:
        B=pair_E_sharp*vec
        if B>-1 and B<2:
            vec1=vec[0:11]
            vec1.set_immutable()
            vec2=vec[11:27]
            if vec1 in splitting_dict.keys():
                splitting_dict[vec1].append(vec2)
            else:
                splitting_dict.update({vec1:[vec[0:11],vec2]})
    return splitting_dict

    
#for this function, X,Y is a singular pair in the octonion notation, for the pointed cubic norm structure (J,E).  For example, one can take X=delta_E_inverse(Xoct) and Y=delta_E_inverse(Y_oct).  m_list is a list of non-negative integers. the function computes Fourier coefficients of Theta_E(m;x,y) for m in the m_list.  (This is a modular form on G2 of weight 4+m.)  It computes these Fourier coefficients for all positive discriminant monic integral binary cubics f(u,v) = u^3 + bu^2v+cuv^3+dv^3 with b in {0,1} and b^2-2c <= n.  The output is a dictionary with keys (b,c,d) and corresponding value a vector of the coefficients.  The j-th component of this vector corresponds to the j-th entry in m_list.  These coefficients are always elements of the quadratic field K.

def G2_FC_dict_E(a_split_dict,X,Y,n,m_list):
    L_m_list=len(m_list)
    coeff_dict=initialize_dict4(n,L_m_list)
    vec_X_1=octonion_to_vector(X[3],coxETFK,-1);vec_X1_Q=vec_X_1*Q_E8_gram
    vec_X_2=octonion_to_vector(X[4],coxETFK,-1);vec_X2_Q=vec_X_2*Q_E8_gram
    vec_X_3=octonion_to_vector(X[5],coxETFK,-1);vec_X3_Q=vec_X_3*Q_E8_gram
    vec_Y_1=octonion_to_vector(Y[3],coxETFK,-1);vec_Y1_Q=vec_Y_1*Q_E8_gram
    vec_Y_2=octonion_to_vector(Y[4],coxETFK,-1);vec_Y2_Q=vec_Y_2*Q_E8_gram
    vec_Y_3=octonion_to_vector(Y[5],coxETFK,-1);vec_Y3_Q=vec_Y_3*Q_E8_gram
    pair_E_X=vector([jordan_pairing_E(X,TcoxK[j],-1) for j in range(27)])
    pair_E_X0=pair_E_X[0:11];pair_E_X1=pair_E_X[11:27]
    pair_I_X=vector([jordan_pairing(X,TcoxK[j],-1) for j in range(27)])
    pair_I_X0=pair_I_X[0:11];pair_I_X1=pair_I_X[11:27]
    pair_E_Y=vector([jordan_pairing_E(Y,TcoxK[j],-1) for j in range(27)])
    pair_E_Y0=pair_E_Y[0:11];pair_E_Y1=pair_E_Y[11:27]
    pair_I_Y=vector([jordan_pairing(Y,TcoxK[j],-1) for j in range(27)])
    pair_I_Y0=pair_I_Y[0:11];pair_I_Y1=pair_I_Y[11:27]
    pair_I_E=vector([jordan_pairing(E_oct,TcoxK[j],-1) for j in range(27)])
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
    for key in a_split_dict.keys():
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
        for p in range(1,L):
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
            val_vector=vector([val^(m_list[j]) for j in range(L_m_list)])
            if (B,C,D) in coeff_dict.keys():
                coeff_dict[(B,C,D)]=(coeff_dict[(B,C,D)]+val_vector)
    return coeff_dict

#Rahul Dalal's explicit formula for the dimension of the space of level one cuspidal quaternionic modular forms on G2 of weight k at least 3

def Dalal_dim_k(k):
    n=k-2
    term1=1/(12096*120)*(n+1)*(3*n+4)*(n+2)*(3*n+5)*(2*n+3)
    term2=1/(216*6)*(n+1)*(n+2)*(2*n+3)
    if n%2==0:
        term3=5/192*1/8*(n+2)*(3*n+4)
    if n%2==1:
        term3=5/192*1/8*(-1)*(n+1)*(3*n+5)
    if n%3==0:
        term4=1/18*(2*n/3+1)
    if (n%3)!=0:
        term4=1/18*(-1)*(floor(n/3)+1)
    if n%4==0:
        term5=1/32*(3*n/2+10)
    if n%4==1:
        term5=1/32*(6*floor(n/4)-4)
    if n%4==2 or n%4==3:
        term5=1/32*(-1)*(2*floor(n/4)+2)
    if n%6==0 or n%6==1:
        term6=1/24*(3*floor(n/6)+5)
    if n%6==2 or n%6==3:
        term6=1/24*(3*floor(n/6)-2)
    if n%6==4 or n%6==5:
        term6=1/24*(3*floor(n/6)+3)
    if n%7==0:
        term7=1/7*1
    if n%7==4:
        term7=-1/7
    if n%7!=0 and n%7!=4:
        term7=0
    if n%8==0:
        term8=1/4
    if n%8==5:
        term8=-1/4
    if n%8!=0 and n%8!=5:
        term8=0
    if n%12==0:
        term9=floor((n+2)/4)*(floor((n+2)/12)-1)
    if n%12==2 or n%12==4 or n%12==6 or n%12==8 or n%12==10:
        term9=floor((n+2)/4)*(floor((n+2)/12))
    if n%12==11:
        term9=-(floor((3*n+5)/12)-1)*(floor((n+3)/12)-1)
    if n%12==3 or n%12==7:
        term9=-(floor((3*n+5)/12)-1)*(floor((n+3)/12))
    if n%12==1 or n%12==5 or n%12==9:
        term9=-(floor((3*n+5)/12))*(floor((n+3)/12))
    return term1+term2+term3+term4+term5+term6+term7+term8+term9
    

# ======================================================================================
# G2_FC_dict_E_v1  --  Stage 1
import numpy as np
import math as _math
import time as _time

_E_V1_TIMING = {'convert': 0.0, 'arith': 0.0, 'powers': 0.0, 'rows': 0}

def _E_dn(q):
    d = q.denominator
    return int(d() if callable(d) else d)

def _E_parts(z, K0):
    l = K0(z).list()
    return QQ(l[0]), QQ(l[1])

def _E_den(flat, K0):
    d = 1
    for z in flat:
        a, b = _E_parts(z, K0)
        d = _math.lcm(d, _E_dn(a), _E_dn(b))
    return int(d)

def _E_int(q):
    if _E_dn(q) != 1:
        raise ValueError("non-integral value after scaling: %s" % (q,))
    return int(q)

def _E_arr(flat, K0, d, shape):
    re = []; im = []
    for z in flat:
        a, b = _E_parts(z, K0)
        re.append(_E_int(a * d)); im.append(_E_int(b * d))
    return (np.array(re, dtype=np.int64).reshape(shape), np.array(im, dtype=np.int64).reshape(shape))

def _E_real_arr(flat, K0, d, shape):
    re, im = _E_arr(flat, K0, d, shape)
    if np.any(im != 0):
        raise ValueError("expected a real constant but found a nonzero imaginary part")
    return re

def _E_side_consts(sc, pE, qs, Ms, K0):
    # sc: X[0],X[1],X[2];  pE: pair_E_X (27);  qs: vec_Xi_Q (3 lists of 8);  Ms: Xi_trilinear (3 lists of 64, row-major)
    flat = list(sc) + list(pE) + [z for q in qs for z in q] + [z for M in Ms for z in M]
    d = _E_den(flat, K0)
    return {'d': d, 's': _E_arr(sc, K0, d, (3,)), 'p': _E_arr(pE, K0, d, (27,)),
            'q': [_E_arr(q, K0, d, (8,)) for q in qs], 'M': [_E_arr(M, K0, d, (8, 8)) for M in Ms]}

def _E_bil(a, M, b):
    return ((a @ M) * b).sum(axis=1)

def _E_side_vals(W, c1, c2, c3, x1, v2, v3, nx1, nx2, nx3, S):
    # returns (E_re, E_im, T_re, T_im) = d * (X_E_T_sum, X_T_sharp_sum)  (resp. Y)
    E = (W @ S['p'][0], W @ S['p'][1])
    P0 = c2 * c3 - nx1
    P1 = c1 * c3 - nx2
    P2 = c1 * c2 - nx3
    out = []
    for part in (0, 1):
        s = S['s'][part]
        q1, q2, q3 = S['q'][0][part], S['q'][1][part], S['q'][2][part]
        M1, M2, M3 = S['M'][0][part], S['M'][1][part], S['M'][2][part]
        T = (s[0] * P0 + s[1] * P1 + s[2] * P2 - c1 * (x1 @ q1) - c2 * (v2 @ q2) - c3 * (v3 @ q3)
             + _E_bil(v2, M1, v3) + _E_bil(v3, M2, x1) + _E_bil(x1, M3, v2))
        out.append(T)
    return E[0], E[1], out[0], out[1]

_E_BASE = 4000000
_E_OFF = 1000000
def _E_code(B, C, D):
    return (B * _E_BASE + (C + _E_OFF)) * _E_BASE + (D + _E_OFF)

def _E_chunk(W, K, SX, SY, vcodes, acc, m_list):
    t0 = _time.perf_counter()
    W = np.ascontiguousarray(W, dtype=np.int64)
    N = W.shape[0]
    c1, c2, c3 = W[:, 0], W[:, 1], W[:, 2]
    x1, v2, v3 = W[:, 3:11], W[:, 11:19], W[:, 19:27]
    Q = K['Q']
    def half_quad(a):
        q = ((a @ Q) * a).sum(axis=1)
        if np.any(q & 1):
            raise ValueError("odd value of v*Q*v")
        return q // 2
    nx1, nx2, nx3 = half_quad(x1), half_quad(v2), half_quad(v3)
    # --- B, C, D (integers)
    Bn = W[:, 0:11] @ K['pB'] + (v2 + v3) @ K['bsp']
    Ci = 2 * (c1 * c2 + c2 * c3 + c3 * c1 - nx1) - 2 * (nx2 + nx3)
    Cr = -c1 * (x1 @ K['bp']) - c2 * (v2 @ K['bp']) - c3 * (v3 @ K['bp']) + _E_bil(v3, K['Mb'], x1) + _E_bil(x1, K['Mb'], v2) + _E_bil(v2, K['Mb'], v3)
    Cn = K['dC'] * Ci + Cr
    Di = c1 * (c2 * c3 - nx1) - c2 * nx2 - c3 * nx3
    Mx = (x1 @ K['T'].reshape(8, 64)).reshape(N, 8, 8)
    Dn = K['dT'] * Di + np.einsum('ni,nij,nj->n', v2, Mx, v3)
    for name, arr, dd in (('B', Bn, K['dB']), ('C', Cn, K['dC']), ('D', Dn, K['dT'])):
        if dd != 1 and np.any(arr % dd):
            raise ValueError("%s is not an integer for some vector" % name)
    B = Bn // K['dB']; Cc = Cn // K['dC']; D = Dn // K['dT']
    if max(np.abs(Cc).max(), np.abs(D).max()) >= _E_OFF:
        raise ValueError("C or D too large for the key packing")
    code = _E_code(B, Cc, D)
    mask = np.isin(code, vcodes)
    _E_V1_TIMING['arith'] += _time.perf_counter() - t0
    _E_V1_TIMING['rows'] += N
    if not mask.any():
        return
    # --- val' only for the rows that hit a key of the dictionary
    t0 = _time.perf_counter()
    idx = np.nonzero(mask)[0]
    Ws = W[idx]
    c1, c2, c3 = c1[idx], c2[idx], c3[idx]
    x1, v2, v3 = x1[idx], v2[idx], v3[idx]
    nx1, nx2, nx3 = nx1[idx], nx2[idx], nx3[idx]
    XEr, XEi, XTr, XTi = _E_side_vals(Ws, c1, c2, c3, x1, v2, v3, nx1, nx2, nx3, SX)
    YEr, YEi, YTr, YTi = _E_side_vals(Ws, c1, c2, c3, x1, v2, v3, nx1, nx2, nx3, SY)
    # overflow guard for the products
    mx = lambda *a: max(int(np.abs(z).max()) for z in a)
    if 2 * (mx(XEr, XEi) * mx(YTr, YTi) + mx(YEr, YEi) * mx(XTr, XTi)) * 2 >= 2 ** 62:
        raise OverflowError("val' may overflow int64 - this n needs the modular version")
    vre = XEr * YTr - XEi * YTi - (YEr * XTr - YEi * XTi)
    vim = XEr * YTi + XEi * YTr - (YEr * XTi + YEi * XTr)
    cs = code[idx]
    order = np.argsort(cs, kind='stable')
    css = cs[order]
    groups = np.split(order, np.flatnonzero(np.diff(css)) + 1)
    _E_V1_TIMING['arith'] += _time.perf_counter() - t0
    t0 = _time.perf_counter()
    m_set = set(m_list); maxm = max(m_list)
    for g in groups:
        r0 = g[0]
        key = (int(B[idx[r0]]), int(Cc[idx[r0]]), int(D[idx[r0]]))
        S = acc.setdefault(key, {})
        a = vre[g].astype(object); b = vim[g].astype(object)
        if 0 in m_set:
            e0 = S.setdefault(0, [0, 0]); e0[0] += len(g)
        pr, pi = a, b
        for e in range(1, maxm + 1):
            if e in m_set:
                ent = S.setdefault(e, [0, 0]); ent[0] += int(pr.sum()); ent[1] += int(pi.sum())
            if e < maxm:
                pr, pi = pr * a - pi * b, pr * b + pi * a
    _E_V1_TIMING['powers'] += _time.perf_counter() - t0

def _E_build_consts(X, Y, K0, pair_E_sharp, beta_vec, beta_star_vec, Q_gram, T_list):
    """Everything is built from the same Sage objects as in G2_FC_dict_E; returns (K, SX, SY, sXY)."""
    beta_pair = beta_vec * Q_gram
    beta_star_pair = beta_star_vec * Q_gram
    beta_tri = matrix_list_to_matrix(T_list, beta_vec)
    Tflat = [e for Mt in T_list for e in Mt.list()]
    dT = _E_den(Tflat, K0)
    pB = pair_E_sharp[0:11].list(); bsp = beta_star_pair.list()
    dB = _E_den(pB + bsp, K0)
    bp = beta_pair.list(); Mb = beta_tri.list()
    dC = _E_den(bp + Mb, K0)
    K = {'Q': np.array([[int(Q_gram[i, j]) for j in range(8)] for i in range(8)], dtype=np.int64),
         'pB': _E_real_arr(pB, K0, dB, (11,)), 'bsp': _E_real_arr(bsp, K0, dB, (8,)), 'dB': dB,
         'bp': _E_real_arr(bp, K0, dC, (8,)), 'Mb': _E_real_arr(Mb, K0, dC, (8, 8)), 'dC': dC,
         'T': _E_real_arr(Tflat, K0, dT, (8, 8, 8)), 'dT': dT}
    sides = []
    for Z in (X, Y):
        vz = [octonion_to_vector(Z[j], coxETFK, -1) for j in (3, 4, 5)]
        qs = [(v * Q_gram).list() for v in vz]
        Ms = [matrix_list_to_matrix(T_list, v).list() for v in vz]
        pE = [jordan_pairing_E(Z, TcoxK[j], -1) for j in range(27)]
        sides.append(_E_side_consts([Z[0], Z[1], Z[2]], pE, qs, Ms, K0))
    return K, sides[0], sides[1]

def G2_FC_dict_E_v1(a_split_dict, X, Y, n, m_list, chunk=100000, timing=False):
    m_list = [int(m) for m in m_list]
    L_m_list = len(m_list)
    coeff_dict = initialize_dict4(n, L_m_list)
    K0 = parent(X[0])
    pair_E_sharp_loc = vector([jordan_pairing(E_oct_sharp, TcoxK[j], -1) for j in range(27)])
    beta_vec = octonion_to_vector(beta_oct, coxETFK, -1)
    beta_star_vec = -octonion_to_vector(beta_oct_p_1, coxETFK, -1)
    K, SX, SY = _E_build_consts(X, Y, K0, pair_E_sharp_loc, beta_vec, beta_star_vec, Q_E8_gram, t3_cox_trilinear2)
    vcodes = np.array(sorted(_E_code(int(b), int(c), int(d)) for (b, c, d) in coeff_dict.keys()), dtype=np.int64)
    for k in _E_V1_TIMING: _E_V1_TIMING[k] = 0.0 if k != 'rows' else 0
    acc = {}
    rows = []
    t0 = _time.perf_counter()
    for key in a_split_dict.keys():
        vec_list = a_split_dict[key]
        h = [int(z) for z in vec_list[0]]
        for p in range(1, len(vec_list)):
            rows.append(h + [int(z) for z in vec_list[p]])
        if len(rows) >= chunk:
            Warr = np.array(rows, dtype=np.int64); rows = []
            _E_V1_TIMING['convert'] += _time.perf_counter() - t0
            _E_chunk(Warr, K, SX, SY, vcodes, acc, m_list)
            t0 = _time.perf_counter()
    if rows:
        Warr = np.array(rows, dtype=np.int64); rows = []
        _E_V1_TIMING['convert'] += _time.perf_counter() - t0
        _E_chunk(Warr, K, SX, SY, vcodes, acc, m_list)
    s = SX['d'] * SY['d']
    for key, S in acc.items():
        comps = []
        for m in m_list:
            re, im = S[m]
            den = QQ(s) ** m
            comps.append(K0([QQ(re) / den, QQ(im) / den]))
        coeff_dict[key] = coeff_dict[key] + vector(K0, comps)
    if timing:
        print("E_v1 timing (s): %s" % _E_V1_TIMING)
    return coeff_dict


# ======================================================================================
# G2_FC_dict_E_v2  --  Stage 2
_E_V2_TIMING = {'enum': 0.0, 'map': 0.0, 'vectors': 0, 'rows': 0}

def _E_finalize(acc, SX, SY, K0, coeff_dict, m_list):
    s = SX['d'] * SY['d']
    for key, S in acc.items():
        comps = []
        for m in m_list:
            re, im = S[m]
            den = QQ(s) ** m
            comps.append(K0([QQ(re) / den, QQ(im) / den]))
        coeff_dict[key] = coeff_dict[key] + vector(K0, comps)

def G2_FC_dict_E_v2(X, Y, n, m_list, chunk=200000, timing=False):
    m_list = [int(m) for m in m_list]
    n = int(n)
    L_m_list = len(m_list)
    coeff_dict = initialize_dict4(n, L_m_list)
    K0 = parent(X[0])
    pair_E_sharp_loc = vector([jordan_pairing(E_oct_sharp, TcoxK[j], -1) for j in range(27)])
    beta_vec = octonion_to_vector(beta_oct, coxETFK, -1)
    beta_star_vec = -octonion_to_vector(beta_oct_p_1, coxETFK, -1)
    K, SX, SY = _E_build_consts(X, Y, K0, pair_E_sharp_loc, beta_vec, beta_star_vec, Q_E8_gram, t3_cox_trilinear2)
    vcodes = np.array(sorted(_E_code(int(b), int(c), int(d)) for (b, c, d) in coeff_dict.keys()), dtype=np.int64)
    pfull = pair_E_sharp_loc.list()
    dBf = _E_den(pfull, K0)
    pf = _E_real_arr(pfull, K0, dBf, (27,))
    # ---- LLL-reduced form of the lattice
    Msage = matrix(ZZ, J_E_gram_mat2)
    Uc = Msage.LLL_gram()
    Mnp = np.array([[int(Msage[i, j]) for j in range(27)] for i in range(27)], dtype=np.int64)
    Unp = np.array([[int(Uc[i, j]) for j in range(27)] for i in range(27)], dtype=np.int64)
    if abs(int(round(np.linalg.det(Unp.astype(np.float64))))) != 1:
        raise ValueError("LLL transformation is not unimodular")
    cands = [(Unp.T @ Mnp @ Unp, Unp.T), (Unp @ Mnp @ Unp.T, Unp)]   # (reduced Gram matrix, map y -> x for row vectors)
    Mr, Tmap = min(cands, key=lambda c: int(np.trace(c[0])))
    Tf = Tmap.astype(np.float64); Mf = Mnp.astype(np.float64)
    for k in _E_V1_TIMING: _E_V1_TIMING[k] = 0.0 if k != 'rows' else 0
    for k in _E_V2_TIMING: _E_V2_TIMING[k] = 0.0 if k not in ('vectors', 'rows') else 0
    enum = G2Enum(Mr, float(n) + 0.5)
    buf = np.empty((chunk, 27), dtype=np.int32)
    acc = {}
    while True:
        t0 = _time.perf_counter()
        k = enum.fill(buf)
        _E_V2_TIMING['enum'] += _time.perf_counter() - t0
        if k == 0:
            break
        t0 = _time.perf_counter()
        Xf = np.rint(buf[:k].astype(np.float64) @ Tf)
        q = np.rint(((Xf @ Mf) * Xf).sum(axis=1) / 2.0)
        Xi = Xf.astype(np.int64)
        good = (q <= n)
        Bf = Xi @ pf
        sel = good & (Bf > -dBf) & (Bf < 2 * dBf)
        _E_V2_TIMING['vectors'] += int(good.sum())
        _E_V2_TIMING['rows'] += int(sel.sum())
        W = Xi[sel]
        _E_V2_TIMING['map'] += _time.perf_counter() - t0
        if W.shape[0] > 0:
            _E_chunk(W, K, SX, SY, vcodes, acc, m_list)
    _E_finalize(acc, SX, SY, K0, coeff_dict, m_list)
    if timing:
        print("E_v2 timing (s): enumerate %.2f, map+filter %.2f, arithmetic %.2f, powers %.2f;  vectors %d, loop rows %d" % (
            _E_V2_TIMING['enum'], _E_V2_TIMING['map'], _E_V1_TIMING['arith'], _E_V1_TIMING['powers'],
            _E_V2_TIMING['vectors'], _E_V2_TIMING['rows']))
    return coeff_dict


# ======================================================================================
# G2_FC_dict_E_v3  --  Stage 3
import os as _os

def _E_make_context(X, Y, n, m_list):
    n = int(n)
    coeff_dict = initialize_dict4(n, len(m_list))
    K0 = parent(X[0])
    pair_E_sharp_loc = vector([jordan_pairing(E_oct_sharp, TcoxK[j], -1) for j in range(27)])
    beta_vec = octonion_to_vector(beta_oct, coxETFK, -1)
    beta_star_vec = -octonion_to_vector(beta_oct_p_1, coxETFK, -1)
    K, SX, SY = _E_build_consts(X, Y, K0, pair_E_sharp_loc, beta_vec, beta_star_vec, Q_E8_gram, t3_cox_trilinear2)
    vcodes = np.array(sorted(_E_code(int(b), int(c), int(d)) for (b, c, d) in coeff_dict.keys()), dtype=np.int64)
    pfull = pair_E_sharp_loc.list()
    dBf = _E_den(pfull, K0)
    pf = _E_real_arr(pfull, K0, dBf, (27,))
    Msage = matrix(ZZ, J_E_gram_mat2)
    Uc = Msage.LLL_gram()
    Mnp = np.array([[int(Msage[i, j]) for j in range(27)] for i in range(27)], dtype=np.int64)
    Unp = np.array([[int(Uc[i, j]) for j in range(27)] for i in range(27)], dtype=np.int64)
    if abs(int(round(np.linalg.det(Unp.astype(np.float64))))) != 1:
        raise ValueError("LLL transformation is not unimodular")
    cands = [(Unp.T @ Mnp @ Unp, Unp.T), (Unp @ Mnp @ Unp.T, Unp)]
    Mr, Tmap = min(cands, key=lambda c: int(np.trace(c[0])))
    return {'coeff_dict': coeff_dict, 'K0': K0, 'K': K, 'SX': SX, 'SY': SY, 'vcodes': vcodes, 'pf': pf, 'dBf': dBf,
            'Mr': Mr, 'Tf': Tmap.astype(np.float64), 'Mf': Mnp.astype(np.float64)}

def _E_scan(ctx, prefix, chunk, acc, n, m_list):
    """enumerate the subtree below `prefix` (None = everything); add the power sums to acc; return (vectors, rows)"""
    enum = G2Enum(ctx['Mr'], float(n) + 0.5) if prefix is None else G2Enum(ctx['Mr'], float(n) + 0.5, prefix)
    buf = np.empty((chunk, 27), dtype=np.int32)
    nv = 0; nr = 0
    while True:
        k = enum.fill(buf)
        if k == 0:
            break
        Xf = np.rint(buf[:k].astype(np.float64) @ ctx['Tf'])
        q = np.rint(((Xf @ ctx['Mf']) * Xf).sum(axis=1) / 2.0)
        Xi = Xf.astype(np.int64)
        good = (q <= n)
        Bf = Xi @ ctx['pf']
        sel = good & (Bf > -ctx['dBf']) & (Bf < 2 * ctx['dBf'])
        nv += int(good.sum()); nr += int(sel.sum())
        W = Xi[sel]
        if W.shape[0] > 0:
            _E_chunk(W, ctx['K'], ctx['SX'], ctx['SY'], ctx['vcodes'], acc, m_list)
    return nv, nr

def _E_merge(acc, other):
    for key, S in other.items():
        tgt = acc.setdefault(key, {})
        for m, (re, im) in S.items():
            e = tgt.setdefault(m, [0, 0]); e[0] += re; e[1] += im

def _E_run(ctx, n, m_list, nproc, chunk, depth, verbose=True):
    n = int(n)
    acc = {}
    if nproc == 1:
        nv, nr = _E_scan(ctx, None, chunk, acc, n, m_list)
        return acc, nv, nr
    import multiprocessing, traceback, time
    prefixes = G2Enum(ctx['Mr'], float(n) + 0.5).prefixes(depth)
    npre = len(prefixes)
    mp = multiprocessing.get_context("fork")          # children inherit ctx; nothing big is pickled
    tq = mp.Queue(); rq = mp.Queue()
    for p in prefixes:
        tq.put(p)
    for _ in range(nproc):
        tq.put(None)
    def worker(k):
        try:
            acc_w = {}; nv = 0; nr = 0; done = 0
            while True:
                p = tq.get()
                if p is None:
                    break
                a, b = _E_scan(ctx, p, chunk, acc_w, n, m_list)
                nv += a; nr += b; done += 1
                if done % 20 == 0:
                    rq.put(('prog', k, 20))
            rq.put(('done', k, acc_w, nv, nr, None))
        except BaseException:
            rq.put(('done', k, None, 0, 0, traceback.format_exc()))
    procs = [mp.Process(target=worker, args=(k,)) for k in range(nproc)]
    for pr in procs:
        pr.start()
    t0 = time.perf_counter(); tasks_done = 0; finished = 0; nv = 0; nr = 0; err = None; last = 0
    while finished < nproc:
        msg = rq.get()
        if msg[0] == 'prog':
            tasks_done += msg[2]
            if verbose and tasks_done - last >= max(20, npre // 20):
                last = tasks_done
                print("   ... %d / %d pieces done, %.0f s elapsed" % (tasks_done, npre, time.perf_counter() - t0), flush=True)
        else:
            finished += 1
            _, k, acc_w, a, b, e = msg
            if e is not None:
                err = e
            else:
                _E_merge(acc, acc_w); nv += a; nr += b
    for pr in procs:
        pr.join()
    if err is not None:
        raise RuntimeError("a worker process failed:\n" + err)
    return acc, nv, nr

def G2_FC_dict_E_v3(X, Y, n, m_list, nproc=None, chunk=200000, depth=5, timing=False):
    m_list = [int(m) for m in m_list]
    n = int(n)
    if nproc is None:
        nproc = _os.cpu_count() or 1
    nproc = max(1, int(nproc))
    ctx = _E_make_context(X, Y, n, m_list)
    t0 = _time.perf_counter()
    acc, nv, nr = _E_run(ctx, n, m_list, nproc, chunk, depth)
    t_run = _time.perf_counter() - t0
    coeff_dict = ctx['coeff_dict']
    _E_finalize(acc, ctx['SX'], ctx['SY'], ctx['K0'], coeff_dict, m_list)
    if timing:
        print("E_v3: %d processes, enumeration+arithmetic %.2f s; vectors %d, loop rows %d" % (nproc, t_run, nv, nr), flush=True)
    return coeff_dict


# ======================================================================================
# G2_FC_dict_E_v4  --  Stage 4 

def _E_make_kernel(ctx, m_list):
    K = ctx['K']
    if K['dB'] != 1 or K['dC'] != 1 or K['dT'] != 1:
        raise ValueError("kernel needs dB = dC = dT = 1")
    keys = [(int(b), int(c), int(d)) for (b, c, d) in ctx['coeff_dict'].keys()]
    return ERows(K['Q'], K['pB'], K['bsp'], K['bp'], K['Mb'], K['T'], ctx['SX'], ctx['SY'], keys, m_list)

def _E_scan4(ctx, kern, prefix, chunk, n):
    enum = G2Enum(ctx['Mr'], float(n) + 0.5) if prefix is None else G2Enum(ctx['Mr'], float(n) + 0.5, prefix)
    buf = np.empty((chunk, 27), dtype=np.int32)
    nv = 0; nr = 0
    while True:
        k = enum.fill(buf)
        if k == 0:
            break
        Xf = np.rint(buf[:k].astype(np.float64) @ ctx['Tf'])
        q = np.rint(((Xf @ ctx['Mf']) * Xf).sum(axis=1) / 2.0)
        Xi = Xf.astype(np.int64)
        good = (q <= n)
        Bf = Xi @ ctx['pf']
        sel = good & (Bf > -ctx['dBf']) & (Bf < 2 * ctx['dBf'])
        nv += int(good.sum()); nr += int(sel.sum())
        W = Xi[sel]
        if W.shape[0] > 0:
            kern.run(np.ascontiguousarray(W, dtype=np.int32))
    return nv, nr

def _E_run4(ctx, n, m_list, nproc, chunk, depth, verbose=True):
    n = int(n)
    if nproc == 1:
        kern = _E_make_kernel(ctx, m_list)
        nv, nr = _E_scan4(ctx, kern, None, chunk, n)
        return kern.result(), nv, nr
    import multiprocessing, traceback, time
    prefixes = G2Enum(ctx['Mr'], float(n) + 0.5).prefixes(depth)
    npre = len(prefixes)
    mp = multiprocessing.get_context("fork")
    tq = mp.Queue(); rq = mp.Queue()
    for p in prefixes:
        tq.put(p)
    for _ in range(nproc):
        tq.put(None)
    def worker(k):
        try:
            kern = _E_make_kernel(ctx, m_list)
            nv = 0; nr = 0; done = 0
            while True:
                p = tq.get()
                if p is None:
                    break
                a, b = _E_scan4(ctx, kern, p, chunk, n)
                nv += a; nr += b; done += 1
                if done % 20 == 0:
                    rq.put(('prog', k, 20))
            rq.put(('done', k, kern.result(), nv, nr, None))
        except BaseException:
            rq.put(('done', k, None, 0, 0, traceback.format_exc()))
    procs = [mp.Process(target=worker, args=(k,)) for k in range(nproc)]
    for pr in procs:
        pr.start()
    acc = {}
    t0 = time.perf_counter(); tasks_done = 0; finished = 0; nv = 0; nr = 0; err = None; last = 0
    while finished < nproc:
        msg = rq.get()
        if msg[0] == 'prog':
            tasks_done += msg[2]
            if verbose and tasks_done - last >= max(20, npre // 20):
                last = tasks_done
                print("   ... %d / %d pieces done, %.0f s elapsed" % (tasks_done, npre, time.perf_counter() - t0), flush=True)
        else:
            finished += 1
            _, k, acc_w, a, b, e = msg
            if e is not None:
                err = e
            else:
                _E_merge(acc, acc_w); nv += a; nr += b
    for pr in procs:
        pr.join()
    if err is not None:
        raise RuntimeError("a worker process failed:\n" + err)
    return acc, nv, nr

def G2_FC_dict_E_v4(X, Y, n, m_list, nproc=None, chunk=200000, depth=5, timing=False):
    m_list = [int(m) for m in m_list]
    n = int(n)
    if nproc is None:
        nproc = _os.cpu_count() or 1
    nproc = max(1, int(nproc))
    ctx = _E_make_context(X, Y, n, m_list)
    t0 = _time.perf_counter()
    acc, nv, nr = _E_run4(ctx, n, m_list, nproc, chunk, depth)
    t_run = _time.perf_counter() - t0
    coeff_dict = ctx['coeff_dict']
    _E_finalize(acc, ctx['SX'], ctx['SY'], ctx['K0'], coeff_dict, m_list)
    if timing:
        print("E_v4: %d processes, enumeration+kernel %.2f s; vectors %d, loop rows %d" % (nproc, t_run, nv, nr), flush=True)
    return coeff_dict



# ======================================================================================
# G2_FC_dict_E_v5  --  Stage 5

def _E_make_fused(ctx, n, m_list, half):
    K = ctx['K']
    if K['dB'] != 1 or K['dC'] != 1 or K['dT'] != 1:
        raise ValueError("kernel needs dB = dC = dT = 1")
    keys = [(int(b), int(c), int(d)) for (b, c, d) in ctx['coeff_dict'].keys()]
    Tmap = np.rint(ctx['Tf']).astype(np.int64)
    return EFused(ctx['Mr'], Tmap, float(n) + 0.5, K['Q'], K['pB'], K['bsp'], K['bp'], K['Mb'], K['T'],
                  ctx['SX'], ctx['SY'], keys, m_list, bool(half))

def _E_pieces(ctx, n, depth, half):
    pre = G2Enum(ctx['Mr'], float(n) + 0.5).prefixes(depth)
    if half:
        keep = []
        for p in pre:
            nz = [z for z in p if z != 0]
            if not nz or nz[0] > 0:
                keep.append(p)
        pre = keep
    return pre

def _E_run5(ctx, n, m_list, nproc, depth, half, verbose=True):
    n = int(n)
    pieces = _E_pieces(ctx, n, depth, half)
    npre = len(pieces)
    def vectors(leaves):
        return 2 * leaves - 1 if half else leaves
    if nproc == 1:
        f = _E_make_fused(ctx, n, m_list, half)
        for p in pieces:
            f.run_piece(p)
        nl, na = f.counts()
        return f.result(), vectors(nl), na
    import multiprocessing, traceback, time
    mp = multiprocessing.get_context("fork")
    tq = mp.Queue(); rq = mp.Queue()
    for p in pieces:
        tq.put(p)
    for _ in range(nproc):
        tq.put(None)
    def worker(k):
        try:
            f = _E_make_fused(ctx, n, m_list, half)
            done = 0
            while True:
                p = tq.get()
                if p is None:
                    break
                f.run_piece(p); done += 1
                if done % 20 == 0:
                    rq.put(('prog', k, 20))
            nl, na = f.counts()
            rq.put(('done', k, f.result(), nl, na, None))
        except BaseException:
            rq.put(('done', k, None, 0, 0, traceback.format_exc()))
    procs = [mp.Process(target=worker, args=(k,)) for k in range(nproc)]
    for pr in procs:
        pr.start()
    acc = {}
    t0 = time.perf_counter(); tasks_done = 0; finished = 0; nl_tot = 0; na_tot = 0; err = None; last = 0
    while finished < nproc:
        msg = rq.get()
        if msg[0] == 'prog':
            tasks_done += msg[2]
            if verbose and tasks_done - last >= max(20, npre // 20):
                last = tasks_done
                print("   ... %d / %d pieces done, %.0f s elapsed" % (tasks_done, npre, time.perf_counter() - t0), flush=True)
        else:
            finished += 1
            _, k, acc_w, a, b, e = msg
            if e is not None:
                err = e
            else:
                _E_merge(acc, acc_w); nl_tot += a; na_tot += b
    for pr in procs:
        pr.join()
    if err is not None:
        raise RuntimeError("a worker process failed:\n" + err)
    return acc, vectors(nl_tot), na_tot

def G2_FC_dict_E_v5(X, Y, n, m_list, nproc=None, depth=5, half=True, timing=False):
    m_list = [int(m) for m in m_list]
    n = int(n)
    if nproc is None:
        nproc = _os.cpu_count() or 1
    nproc = max(1, int(nproc))
    ctx = _E_make_context(X, Y, n, m_list)
    t0 = _time.perf_counter()
    acc, nv, na = _E_run5(ctx, n, m_list, nproc, depth, half)
    t_run = _time.perf_counter() - t0
    coeff_dict = ctx['coeff_dict']
    _E_finalize(acc, ctx['SX'], ctx['SY'], ctx['K0'], coeff_dict, m_list)
    if timing:
        print("E_v5: %d processes, half=%s, enumeration+kernel %.2f s; vectors %d, key contributions %d" % (nproc, half, t_run, nv, na), flush=True)
    return coeff_dict



# ======================================================================================
# G2_FC_dict_E_v5long  --  Stage 5
# Splits into blocks and saves each block, good for longer runs where computer could crash

def _E_run_pieces(ctx, n, m_list, nproc, pieces, half):
    # runs the given prefix pieces; returns (acc, number_of_leaves, number_of_adds)
    if nproc == 1 or len(pieces) < 2 * nproc:
        f = _E_make_fused(ctx, n, m_list, half)
        for p in pieces:
            f.run_piece(p)
        nl, na = f.counts()
        return f.result(), nl, na
    import multiprocessing, traceback
    mp = multiprocessing.get_context("fork")
    tq = mp.Queue(); rq = mp.Queue()
    for p in pieces:
        tq.put(p)
    for _ in range(nproc):
        tq.put(None)
    def worker(k):
        try:
            f = _E_make_fused(ctx, n, m_list, half)
            while True:
                p = tq.get()
                if p is None:
                    break
                f.run_piece(p)
            nl, na = f.counts()
            rq.put((k, f.result(), nl, na, None))
        except BaseException:
            rq.put((k, None, 0, 0, traceback.format_exc()))
    procs = [mp.Process(target=worker, args=(k,)) for k in range(nproc)]
    acc = {}; nl_tot = 0; na_tot = 0; err = None
    try:
        for pr in procs:
            pr.start()
        for _ in range(nproc):
            k, a, nl, na, e = rq.get()
            if e is not None:
                err = e
            else:
                _E_merge(acc, a); nl_tot += nl; na_tot += na
        for pr in procs:
            pr.join()
    finally:
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
    if err is not None:
        raise RuntimeError("a worker process failed:\n" + err)
    return acc, nl_tot, na_tot

def _E_ckpt_read(ckpt, meta):
    import pickle
    if not _os.path.exists(ckpt):
        return None
    try:
        with open(ckpt, "rb") as fh:
            st = pickle.load(fh)
        if st.get("meta") != meta:
            raise ValueError("the checkpoint file %s belongs to a different run (%s, not %s)" % (ckpt, st.get("meta"), meta))
        return st
    except ValueError:
        raise
    except Exception as e:
        print("   (checkpoint %s unreadable: %r -- starting from scratch)" % (ckpt, e), flush=True)
        return None

def _E_ckpt_write(ckpt, st):
    import pickle
    tmp = ckpt + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(st, fh, protocol=4)
    _os.replace(tmp, ckpt)

def G2_FC_dict_E_v5b(X, Y, n, m_list, ckpt, nproc=None, depth=5, nbatch=60, timing=False, max_batches=None):
    m_list = [int(m) for m in m_list]
    n = int(n); depth = int(depth); nbatch = int(nbatch)
    if nproc is None:
        nproc = _os.cpu_count() or 1
    nproc = max(1, int(nproc))
    half = True
    meta = {"n": n, "m_list": m_list, "depth": depth, "nbatch": nbatch}
    ctx = _E_make_context(X, Y, n, m_list)
    pieces = _E_pieces(ctx, n, depth, half)
    batches = [pieces[i::nbatch] for i in range(nbatch)]
    st = _E_ckpt_read(ckpt, meta)
    if st is None:
        st = {"meta": meta, "done": [], "acc": {}, "leaves": 0, "adds": 0, "seconds": 0.0}
    else:
        print("   resuming from %s: %d of %d batches already done (%.0f s of earlier work)" % (ckpt, len(st["done"]), nbatch, st["seconds"]), flush=True)
    todo = [b for b in range(nbatch) if b not in st["done"]]
    new_done = 0
    t_start = _time.perf_counter()
    for b in todo:
        if max_batches is not None and new_done >= max_batches:
            return None
        t0 = _time.perf_counter()
        acc, nl, na = _E_run_pieces(ctx, n, m_list, nproc, batches[b], half)
        _E_merge(st["acc"], {k: {m: (int(re), int(im)) for m, (re, im) in S.items()} for k, S in acc.items()})
        st["done"].append(b); st["leaves"] += nl; st["adds"] += na
        dt = _time.perf_counter() - t0
        st["seconds"] += dt
        _E_ckpt_write(ckpt, st)
        new_done += 1
        left = nbatch - len(st["done"])
        if timing or True:
            print("   batch %d done (%d / %d), %.1f s; about %.0f s remaining" % (b, len(st["done"]), nbatch, dt, left * (_time.perf_counter() - t_start) / new_done), flush=True)
    coeff_dict = ctx['coeff_dict']
    _E_finalize(st["acc"], ctx['SX'], ctx['SY'], ctx['K0'], coeff_dict, m_list)
    if timing:
        print("E_v5b: %d processes, total work time %.1f s, vectors %d, key contributions %d" % (nproc, st["seconds"], 2 * st["leaves"] - 1, st["adds"]), flush=True)
    return coeff_dict
