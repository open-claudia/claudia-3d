import numpy as np,sys
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import RBFInterpolator
z=np.load('ict.npz');V=z['V'].astype(float);ids=z['ids'].astype(float)
import json
man=json.load(open('../app/assets/claudia.json'));s1=np.load('stage_lm.npz')
P=s1['full'][:9409]  # rendered geometry (m)
r=np.load('t/lm_r.npy')[:468];W=900
# camera (0,1.64,2.2) fov 9 looking -z
f=(W/2)/np.tan(np.radians(4.5));dz=2.2-P[:,2];px=W/2+P[:,0]*f/dz;py=W/2-(P[:,1]-1.64)*f/dz
from scipy.spatial import cKDTree
F=z['F'][:9230];nz=np.zeros(len(P));
from meshlib import tris,normals
nz=normals(P,tris(F))[:,2]
# exclude hidden: keep front facing, and front-most in a small cell
ok=nz>.05
cell={}
for i in np.where(ok)[0]:
    k=(int(px[i]//5),int(py[i]//5));cell[k]=max(cell.get(k,-9),P[i,2])
ok&=np.array([P[i,2]>cell.get((int(px[i]//5),int(py[i]//5)),-9)-.008 for i in range(len(P))])
I=np.where(ok)[0];dd,k=cKDTree(np.c_[px,py][I]).query(r[:,:2],k=3);k=I[k];w=1/(dd+.05);w/=w.sum(1,keepdims=True)
good=dd[:,0]<9;print('landmarks matched',good.sum())
oval=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
good[[10,338,297,332,284,251,389,356,127,162,21,54,103,67,109]]=False
up=np.where(r[:,1]<r[[70,300],1].min()-45)[0];good[up]=False
g=np.where(good)[0]
nid=100;P0=(V[k]*w[...,None]).sum(1)[g];D=(ids[:,k]*w[None,...,None]).sum(2)[:,g]
wt=np.ones(468);lips=[61,146,91,181,84,17,314,405,321,375,291,185,40,39,37,0,267,269,270,409,78,95,88,178,87,14,317,402,318,324,308,191,80,81,82,13,312,311,310,415]
wt[lips]=2.;wt[oval]=.6
eyesL=[33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246,263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466];wt[eyesL]=2.
wt[[1,2,4,5,6,195,197,168,98,327,64,294,48,278]]=1.7
wt=wt[g]*np.sqrt(68/len(g))
views=[('front',1.),('q1',.5),('q2',.5)];c0=np.load('fit.npz')['c'];L=[np.load(f'lm_{n}.npy')[:468][g] for n,_ in views];sc=[l[:,0].std() for l in L]
def proj(p,c):
    q=R.from_rotvec(c[:3]).apply(p);s=np.exp(c[3]);u=q[:,:2]*s/(1-q[:,2:]/(c[6]*10))+c[4:6]*100;return u,q[:,2]*s
def res(x,full=True):
    a=x[:nid];c=x[nid:].reshape(-1,7);p=P0+np.tensordot(a,D,1);o=[]
    for (n,kk),l,cc,s in zip(views,L,c,sc):
        u,zz=proj(p,cc);e=u-l[:,:2]*[1,-1];h=zz+l[:,2];h-=h.mean()
        w_=wt.copy();
        o.append((e/s*kk*w_[:,None]*60).ravel());o.append(h/s*kk*w_*60*.3)
    return np.concatenate(o+[a*LAM,(c[:,6]-9)*3])
LAM=float(sys.argv[1]) if len(sys.argv)>1 else 1.4
x=least_squares(res,np.concatenate([np.zeros(nid),c0.ravel()]),max_nfev=25,method='trf')
a=x.x[:nid];c=x.x[nid:].reshape(-1,7);p=P0+np.tensordot(a,D,1)
u,_=proj(p,c[0]);e=(L[0][:,:2]*[1,-1]-u);print('err px',np.abs(e).mean(0),'max a',np.abs(a).max(),'cost',x.cost,'pose',np.round(c[0],2))
e/=np.exp(c[0][3])/(1-p[:,2:]/90)
# mirror residual
mir=cKDTree(P0*[-1,1,1]).query(P0)[1];e=(e+e[mir]*[-1,1])/2
gi={v:i for i,v in enumerate(g)}
for A_,B_ in zip([191,80,81,82,13,312,311,310,415],[95,88,178,87,14,317,402,318,324]):
    m_=(e[gi[A_]]+e[gi[B_]])/2;m_[1]-=0;e[gi[A_]]=e[gi[B_]]=m_
ov=np.isin(g,oval);e[ov]*=.4
np.savez('fit.npz',a=a,c=np.load('fit.npz')['c'],c2=c);np.savez('corr.npz',g=g,p=p,d=np.c_[e,np.zeros(len(p))],chin=np.load('corr.npz')['chin'])
