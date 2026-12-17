import numpy as np
K=40
# ROM: per 10-bit index of Dn in [2^19,2^20): intercept c0 = round(2^K/x0), slope s = round((g(x0)-g(x1)))
idx=np.arange(1024); x0=(1<<19)+idx*512; x1=x0+512
c0=np.floor((2.0**K)/x0+0.5).astype(np.int64)
s=np.floor((2.0**K)/x0-(2.0**K)/x1+0.5).astype(np.int64)
print('c0 bits',int(c0.max()).bit_length(),'s bits',int(s.max()).bit_length())
def div(A,D):
    sh=np.where(D<(1<<17),3,np.where(D<(1<<18),2,np.where(D<(1<<19),1,0)))
    Dn=D<<sh; i=(Dn>>9)&1023; f=Dn&511
    R=c0[i]-((s[i]*f)>>9)
    q0=(A*R)>>(K-sh)
    r=A-q0*D
    q=np.where(r<0,q0-1,np.where(r>=D,q0+1,q0))
    return q,q0
rng=np.random.default_rng(0)
bad=0;maxe=0
for trial in range(40):
    D=rng.integers(65536,589825,500000)
    if trial==0: D=np.arange(65536,589825)
    A=(rng.random(D.size)*(D*32767.5+1)).astype(np.int64)
    if trial%3==1: A=D*32767+D//2
    if trial%3==2: A=rng.integers(0,D)
    q,q0=div(A,D); ex=A//D
    bad+=int((q!=ex).sum()); maxe=max(maxe,int(np.abs(q0-ex).max()))
    # also verify q within [0, 32767]
print('mismatch',bad,'max |q0-q|',maxe, 'R max bits', int((c0).max()).bit_length())
