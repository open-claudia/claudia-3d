import numpy as np
from collections import defaultdict
def cc(V,F,A=None,smooth=True):
    """Catmull-Clark once. F (n,4) with -1 for tris. A: linear attributes."""
    n=len(V);tri=F[:,3]<0
    cnt=np.where(tri,3,4);Fc=np.where(F<0,0,F)
    fp=(V[Fc]*(F>=0)[...,None]).sum(1)/cnt[:,None]
    fa=None if A is None else (A[Fc]*(F>=0)[...,None]).sum(1)/cnt[:,None]
    e=[];ef=[];
    nx=np.where(tri[:,None],np.array([1,2,0,-1]),np.array([1,2,3,0]))
    for k in range(4):
        m=F[:,k]>=0;a=F[m,k];b=F[m][np.arange(m.sum()),nx[m,k]];e.append(np.stack([a,b],1));ef.append(np.stack([np.where(m)[0],np.full(m.sum(),k)],1))
    e=np.concatenate(e);ef=np.concatenate(ef);s=np.sort(e,1)
    u,inv=np.unique(s,axis=0,return_inverse=True);inv=inv.ravel();ne=len(u)
    c=np.bincount(inv,minlength=ne)
    mid=(V[u[:,0]]+V[u[:,1]])/2;fsum=np.zeros((ne,3));np.add.at(fsum,inv,fp[ef[:,0]])
    bd=c!=2
    ep=np.where(bd[:,None],mid,(V[u[:,0]]+V[u[:,1]]+fsum)/4)
    if smooth:
        val=np.bincount(u.ravel(),minlength=n).astype(float)
        R_=np.zeros((n,3));np.add.at(R_,u[:,0],mid);np.add.at(R_,u[:,1],mid);R_/=np.maximum(val,1)[:,None]
        Q=np.zeros((n,3));qc=np.zeros(n)
        for k in range(4):
            m=F[:,k]>=0;np.add.at(Q,F[m,k],fp[m]);np.add.at(qc,F[m,k],1)
        Q/=np.maximum(qc,1)[:,None]
        nv=np.where(val[:,None]>2,(Q+2*R_+(val[:,None]-3)*V)/np.maximum(val,1)[:,None],V)
        isb=np.zeros(n,bool);isb[u[bd].ravel()]=True
        bs=np.zeros((n,3));bc=np.zeros(n);np.add.at(bs,u[bd,0],V[u[bd,1]]);np.add.at(bs,u[bd,1],V[u[bd,0]]);np.add.at(bc,u[bd].ravel(),1)
        nv[isb]=np.where(bc[isb,None]==2,V[isb]*.75+bs[isb]*.125,V[isb])
    else:nv=V;ep=mid
    NV=np.concatenate([nv,ep,fp]);NA=None if A is None else np.concatenate([A,(A[u[:,0]]+A[u[:,1]])/2,fa])
    en=np.full(F.shape,-1);en[ef[:,0],ef[:,1]]=n+inv
    out=[]
    for k in range(4):
        m=F[:,k]>=0;pk=np.where(tri,(k-1)%3,(k-1)%4)[m];mm=np.where(m)[0]
        out.append(np.stack([F[m,k],en[m,k],n+ne+mm,en[mm,pk]],1))
    return NV,np.concatenate(out),NA
def tris(F):
    a=F[:,:3];m=F[:,3]>=0;return np.concatenate([a,F[m][:,[0,2,3]]])
def compact(V,T,A):
    u,i=np.unique(T,return_inverse=True);return V[u],i.reshape(T.shape),None if A is None else A[u]
def clip(V,T,A,f):
    """keep f>0, splitting triangles on the zero line"""
    X=np.concatenate([V,A],1);X=list(X);n=len(X);cache={};out=[]
    pos=f>0;k=pos[T].sum(1);out=[tuple(t) for t in T[k==3]]
    def cut(a,b):
        q=(min(a,b),max(a,b))
        if q not in cache:
            t=f[a]/(f[a]-f[b]);X.append(X[a]*(1-t)+X[b]*t);cache[q]=len(X)-1
        return cache[q]
    for t in T[(k==1)|(k==2)]:
        t=list(t)
        if pos[t].sum()==1:
            while not pos[t[0]]:t=t[1:]+t[:1]
            out.append((t[0],cut(t[0],t[1]),cut(t[0],t[2])))
        else:
            while pos[t[0]]:t=t[1:]+t[:1]
            a,b=cut(t[1],t[0]),cut(t[2],t[0]);out+=[(t[1],t[2],b),(t[1],b,a)]
    X=np.array(X);return compact(X[:,:3],np.array(out),X[:,3:])
def normals(V,T):
    a,b,c=V[T].transpose(1,0,2);n=np.cross(b-a,c-a);N=np.zeros_like(V)
    for k in range(3):np.add.at(N,T[:,k],n)
    return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12)
def edges(T):
    e=np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]);s=np.sort(e,1);u,i,c=np.unique(s,axis=0,return_index=True,return_counts=True);return u,e[i[c==1]]
def lap(V,T,it,k=.5,fix=None,keepb=True):
    u,b=edges(T);n=len(V);V=V.copy();d=np.bincount(u.ravel(),minlength=n)[:,None]
    bm=np.zeros(n,bool);bm[b.ravel()]=True
    for _ in range(it):
        S=np.zeros_like(V);np.add.at(S,u[:,0],V[u[:,1]]);np.add.at(S,u[:,1],V[u[:,0]])
        N=V+(S/np.maximum(d,1)-V)*k
        if keepb and bm.any():
            B=np.zeros_like(V);np.add.at(B,b[:,0],V[b[:,1]]);np.add.at(B,b[:,1],V[b[:,0]]);N[bm]=V[bm]+(B[bm]/2-V[bm])*k
        if fix is not None:N=np.where(np.broadcast_to(fix,V.shape[:1])[:,None],V,N)
        V=N
    return V
def loops(T):
    _,b=edges(T);nx=dict(b.tolist());out=[]
    while nx:
        s=next(iter(nx));l=[s];c=nx.pop(s)
        while c!=s and c in nx:l.append(c);c=nx.pop(c)
        out.append(l)
    return out
def tube(P,r,k=8,flat=1.,N=None,A=None):
    """closed tube round loop P with normal hint N"""
    t=np.roll(P,-1,0)-np.roll(P,1,0);t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-9
    n=N-(N*t).sum(1,keepdims=True)*t;n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9;b=np.cross(t,n)
    a=np.arange(k)*2*np.pi/k;V=(P[:,None]+r*(np.cos(a)[None,:,None]*n[:,None]*flat+np.sin(a)[None,:,None]*b[:,None])).reshape(-1,3)
    m=len(P);i,j=np.meshgrid(np.arange(m),np.arange(k),indexing='ij');q=lambda i,j:(i%m)*k+j%k
    F=np.stack([q(i,j),q(i,j+1),q(i+1,j+1),q(i+1,j)],-1).reshape(-1,4)
    return V,tris(F),None if A is None else np.repeat(A,k,0)
