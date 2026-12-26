# Claudia's bob, grown from the crown: each guide strand slides down a hair envelope wrapped round her own skull.
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,map_coordinates
from meshlib import *
s=np.load('stage1.npz');P=s['full'][:11248];T=s['ft'][:tris(np.load('ict.npz')['F'][:11144]).shape[0]]
N=normals(P,T);rng=np.random.default_rng(7);NS=16000;NP=16
sm=lambda e0,e1,x:(lambda t:t*t*(3-2*t))(np.clip((x-e0)/(e1-e0),0,1))
C=np.array([0,1.68,.016])
ear=(np.abs(P[:,0])>.074)&(P[:,1]>1.585)&(P[:,1]<1.69)&(P[:,2]<.07)
# head radius seen from C, by azimuth (0 = front, + = her left) and elevation
A_=np.radians(np.arange(-180,181,3.));E_=np.radians(np.arange(-60,91,3.))
S=P[~ear]-C;ds=S/np.linalg.norm(S,axis=1,keepdims=True);rs=np.linalg.norm(S,axis=1);tr=cKDTree(ds)
ga,ge=np.meshgrid(A_,E_,indexing='ij');gd=np.stack([np.sin(ga)*np.cos(ge),np.sin(ge),np.cos(ga)*np.cos(ge)],-1)
d,i=tr.query(gd.reshape(-1,3),k=12);w=np.exp(-(d/.07)**2)+1e-9;Rh=((rs[i]*w).sum(1)/w.sum(1)).reshape(ga.shape)
Rh=np.concatenate([Rh[:-1],Rh[:-1],Rh]);Rh=gaussian_filter(Rh,1.0)[len(A_)-1:2*len(A_)-1]
def head(a,e):
    a=(np.degrees(a)+180)%360/3;return map_coordinates(Rh,[a,(np.degrees(e)+60)/3],order=1,mode='nearest')
# roots
cen=P[T].mean(1);ar=np.linalg.norm(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]),axis=1)
phi=np.degrees(np.abs(np.arctan2(cen[:,0],cen[:,2]-.022)))
line=np.interp(phi,[0,25,45,62,78,95,120,150,180],[1.728,1.727,1.716,1.690,1.655,1.640,1.605,1.590,1.585])
ok=(cen[:,1]>line)&(N[T].mean(1)[:,1]>-.6)&~((np.abs(cen[:,0])>.088)&(cen[:,1]<1.69)&(cen[:,2]<.07))
w=ar*ok*(1+1.3*sm(1.71,1.77,cen[:,1])+.5*(phi<55))
f=rng.choice(len(T),NS,p=w/w.sum());u=rng.random((NS,2));m=u.sum(1)>1;u[m]=1-u[m]
R0=P[T[f,0]]*(1-u.sum(1))[:,None]+P[T[f,1]]*u[:,:1]+P[T[f,2]]*u[:,1:]
# the whorl sits a little behind the top; azimuth is measured round it, so everything fans from the crown
K=np.array([.002,0,-.001]);q=R0-C;az0=np.degrees(np.arctan2(q[:,0]-K[0],q[:,2]-K[2]));rho0=np.hypot(q[:,0]-K[0],q[:,2]-K[2])
el0=np.degrees(np.arcsin(q[:,1]/np.linalg.norm(q,axis=1)))
sd=np.where(az0>=0,1,-1);aa=np.abs(az0)
bang=aa<50+rng.normal(0,4,NS);side_=az0+rng.normal(0,3.2,NS);left=bang&(side_>0)
layer=np.clip(sm(8,68,el0)*.86+rng.normal(.08,.13,NS),0,1)
rk=np.argsort(np.argsort(layer+rng.random(NS)*1e-3))/NS;layer=np.where(bang,layer,.35*layer+.65*rk)   # as dense outside as in
# where each strand ends up, in azimuth
j=lambda s_:rng.normal(0,s_,NS)
az1=np.where(bang,np.where(left,np.interp(side_,[0,5,12],[13,24,29])+15*layer+az0.clip(0)*.60,-(np.interp(-side_,[0,7],[4.,9.5])+aa*.90)),sd*np.where(aa<76,64+(aa-50)*.46,aa))+j(1.8)
az1=np.where(bang&~left,az1+rng.exponential(2.6,NS)*(rng.random(NS)<.08),az1)
def thick(a,e):   # hugs the brow in front, stands off at the crown and sides
    fr_=np.interp(e,[-5,12,30,50,70,90],[.0050,.0085,.016,.027,.043,.068]);si=np.interp(e,[-5,20,45,70,90],[.033,.034,.034,.045,.068])*np.interp(np.abs(a),[60,85,130,180],[.80,1.,.92,.84])
    k=sm(46,66,np.abs(a));return fr_*(1-k)+si*k
tt=np.linspace(0,1,72)
cutside=1.527-.006*sm(120,66,np.abs(az1))-.014*sm(92,64,np.abs(az1))
cutbang=np.where(left,1.672-.016*sm(45,72,np.abs(az1)),1.679-.010*sm(28,54,np.abs(az1)))
cut=np.where(bang,cutbang,cutside)+rng.normal(0,.0030,NS)*np.where(bang,.9,1.2)-np.where(rng.random(NS)<.12,rng.random(NS)*.006,0)+(1-layer)*np.where(bang,.004,.003)
X=np.zeros((NS,72,3))
fr=el0/90
for k,t in enumerate(tt):
    # drop: first over the dome (elevation), then straight down
    E=np.where(bang,np.degrees(np.arcsin(np.clip((cut-C[1])/.098,-1,1))),4.)
    a_dome=np.where(bang,1.,.52);v=np.clip(t/a_dome,0,1)
    e=el0+(np.minimum(E,el0-4)-el0)*v
    turn=sm(0,1,v**np.where(left,.85,1.));az=az0+(az1-az0)*turn
    L=np.maximum(el0-e,0)*.0019   # length grown so far
    r=head(np.radians(az),np.radians(e))+.0012+(.002+thick(az,e)*(.12+.88*layer))*sm(0,.034,L+.004)
    p=np.stack([np.sin(np.radians(az))*np.cos(np.radians(e))*r,np.sin(np.radians(e))*r,np.cos(np.radians(az))*np.cos(np.radians(e))*r],1)
    # hanging part of the sides and back
    h=np.clip((t-a_dome)/(1-a_dome+1e-9),0,1);y0=p[:,1]+C[1];rho=np.hypot(p[:,0],p[:,2])
    y=y0+(cut-y0)*h;back=sm(100,160,np.abs(az1))
    bulge=.021*np.sin(np.pi*np.clip(h*.95,0,1))*(.3+.7*layer)*(1-.4*back)-(.024+.013*sm(105,72,np.abs(az1)))*h**2.6*(1-.2*back)-.016*back*h
    rr=(rho+bulge)/np.maximum(rho,1e-6);m=(~bang)&(h>0)
    p[m]=np.c_[p[m,0]*rr[m],y[m]-C[1],p[m,2]*rr[m]]
    # crown offset: strands leave the whorl, not the centre of the skull
    X[:,k]=p+C
R0=R0+np.c_[0*el0,.040*sm(52,82,el0),0*el0]
X[:,0]=R0
o_=X[:,1]-R0;X-= (o_*0)[:,None]
X[:,1:]+=((R0-X[:,1])[:,None]*np.exp(-np.arange(71)/7.)[None,:,None])
for _ in range(8):X[:,1:-1]=X[:,1:-1]*.5+(X[:,2:]+X[:,:-2])*.25
seg=np.linalg.norm(np.diff(X,axis=1),axis=2);cum=np.c_[np.zeros(NS),np.cumsum(seg,1)];tot=cum[:,-1];tn=np.linspace(0,1,NP)
Y=np.zeros((NS,NP,3))
for a in range(NS):
    for c in range(3):Y[a,:,c]=np.interp(tn*tot[a],cum[a],X[a,:,c])
# locks: strands lean towards a neighbour's tip, and every lock wanders a little as one
for n_,pull,wob in((420,.30,.0030),(1900,.42,.0011)):
    gi=rng.choice(NS,n_,replace=False);key=lambda V:np.c_[V[:,-1],V[:,NP//2]*.7];_,g=cKDTree(key(Y[gi])).query(key(Y))
    off=Y[gi][g]-Y;far=np.linalg.norm(off,axis=2).max(1)>.016;off[far]=0
    ph=rng.random((n_,2))*6.28;w1=np.sin(tn[None]*5.2+ph[:,:1])*tn[None]**.8;w2=np.sin(tn[None]*7.1+ph[:,1:])*tn[None]**1.2
    rad=Y-C;rad[...,1]=0;rad/=np.linalg.norm(rad,axis=2,keepdims=True)+1e-9;tan=np.stack([rad[...,2],0*rad[...,0],-rad[...,0]],-1)
    Y+=off*(tn**1.8*pull)[None,:,None]+(rad*w1[g][...,None]*.8+tan*w2[g][...,None])*wob
fly=rng.random(NS)<.03;ax=rng.normal(size=(NS,3))*[1,.5,1]+(R0-C)/.1*(rng.random(NS)*1.5-.3)[:,None]*fly[:,None];Y+=ax[:,None]*(np.sin(tn*2.2)**1.4)[None,:,None]*np.where(fly,.0026,.0007)[:,None,None]
# never inside the skin
q=Y-C;r=np.linalg.norm(q,axis=2);az=np.arctan2(q[...,0],q[...,2]);e=np.arcsin(q[...,1]/r);need=head(az,e)+.0015;fix=(r<need)&(tn>.02)[None]&(e>-.5);Y[fix]=C+(q/r[...,None]*need[...,None])[fix]
streak=left&(aa<4.6+rng.normal(0,.8,NS))&(np.abs(layer-.66)<.20)&(el0<52)|(left&(aa<14)&(el0<52)&(layer<.5)&(rng.random(NS)<.05))
bad=(np.linalg.norm(np.diff(Y,axis=1),axis=2).max(1)>.05)|(tot<.02)|~np.isfinite(Y).all((1,2));Y,layer,streak,bang=Y[~bad],layer[~bad],streak[~bad],bang[~bad]
o=rng.permutation(len(Y));Y,layer,streak,bang=Y[o],layer[o],streak[o],bang[o]
print('strands',len(Y),'dropped',bad.sum(),'bangs',bang.sum(),'streak',streak.sum(),'len',tot.mean(),'bbox',Y.min((0,1)),Y.max((0,1)))
A=Y.reshape(-1,3);m=(np.abs(A[:,1]-1.712)<.012)&(np.abs(np.degrees(np.arctan2(A[:,0],A[:,2]-C[2]))-50)<9);q=A[m];r=np.hypot(q[:,0],q[:,2]-C[2]);cp=q[r>np.percentile(r,88)].mean(0)
nn=np.array([cp[0]*.75,.022,cp[2]-C[2]+.035]);nn/=np.linalg.norm(nn);cp=cp+nn*.014;print('clip',cp,nn)
np.savez('hair.npz',Y=Y,layer=layer,streak=streak,bang=bang,clip=cp,clipn=nn)
