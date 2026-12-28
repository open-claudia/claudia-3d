import numpy as np,json
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import RBFInterpolator
from meshlib import *
z=np.load('ict.npz');b=np.load('body.npz');fit=np.load('fit.npz')
names=list(b['names']);ix={n:i for i,n in enumerate(names)};NB=len(names)
LIFT=.036
# ---------- head: fitted identity + small landmark correction
a=fit['a'];H=z['V'].astype(float)+np.tensordot(a,z['ids'][:len(a)].astype(float),1)
F=z['F'];FT=z['FT'];ex=z['ex'].astype(float);en=list(z['en'])
import importlib.util,sys,io,contextlib
corr=np.load('corr.npz')
rb=RBFInterpolator(corr['p'],corr['d'],kernel='thin_plate_spline',smoothing=.6)
d=rb(H[:,:3]);
c=corr['p'];dist=cKDTree(c).query(H)[0];k=np.exp(-(dist/2.6)**2)[:,None]
d=np.clip(d,-.6,.6)*k;H+=d
# her chin comes to a rounder point than the fitted one
q_=H[:11248];lo_=q_[np.argmin(np.where((np.abs(q_[:,0])<.4)&(q_[:,2]>q_[:,2].max()-5),q_[:,1],99)*1.)];ch_=q_[int(corr['chin'])]
g_=np.exp(-((q_[:,0]-ch_[0])/1.35)**2-((q_[:,1]-ch_[1])/1.0)**2-((q_[:,2]-ch_[2])/2.2)**2);q_[:,1]-=.30*g_
# measured beside the photo: narrower wings on the nose, a chin that tapers
_t=q_[int(corr['chin'])].copy();_n=q_[:,2].max();_tip=q_[np.argmax(q_[:,2])];_g=np.exp(-((q_[:,1]-(_tip[1]-.35))/1.0)**2-(np.abs(q_[:,0])/2.7)**4-((q_[:,2]-_tip[2]+1.4)/2.4)**4);print('nose tip',_tip,'chin',_t)
q_[:,0]*=1-.17*_g
# the front view cannot tell how far a nose stands out: hers is short, with a soft tip
_z0=_tip[2]-3.0;_nz=np.exp(-((q_[:,1]-(_tip[1]+.3))/2.3)**4-(np.abs(q_[:,0])/1.9)**4);_dz=np.clip(q_[:,2]-_z0,0,None);q_[:,2]-=_nz*_dz**2*.085
_m=(q_[:,1]<_t[1]+.4)&(q_[:,2]<_t[2]-1.0)&(q_[:,2]>_t[2]-7.5)&(np.abs(q_[:,0])<5);_f=np.exp(-((q_[:,2]-(_t[2]-3.6))/2.2)**2-((q_[:,1]-(_t[1]-1.2))/1.8)**2-(q_[:,0]/3.6)**2);q_[:,1]+=.75*_f*(q_[:,2]<_t[2]-.6);q_[:,2]-=.35*_f*(q_[:,2]<_t[2]-.6)
_c=np.exp(-((q_[:,1]-_t[1])/1.15)**2)*np.clip((q_[:,2]-_t[2]+6)/4,0,1);q_[:,0]*=1-.10*_c;q_[:,2]+=.10*_c*np.exp(-(q_[:,0]/1.1)**2)
# longer lashes: every lash point moves away from the lid it grows on
_lv=np.unique(F[25304:26384]);_lv=_lv[_lv>=0];_sk=H[:9409];_dd,_ii=cKDTree(_sk).query(H[_lv]);_of=H[_lv]-_sk[_ii];_up=_of[:,1]>0
H[_lv]+=_of*np.where(_up,.5,.4)[:,None]*np.clip(_dd/.12,0,1)[:,None]
# keep each eyeball rigid
for lo,hi in((21451,23021),(23021,24591)):H[lo:hi]+=d[lo:hi].mean(0)-d[lo:hi]
eyeC=[H[21451:23021],H[23021:24591]];eyeC=[(q.max(0)+q.min(0))/2 for q in eyeC];eyeR=[np.ptp(H[21451:23021][:,1])/2]
print('eye centres',eyeC,eyeR)
S=.01*1.02
Vb=b['V']+[0,LIFT,0];rest=b['rest']+[0,LIFT,0];Wb=b['W'];Fb=b['F'];G=b['G']
mhEye=(b['eyeL']+b['eyeR'])/2+[0,LIFT,0]
# place head: neck axes agree at the cut; small pitch keeps gaze level
mid=(eyeC[0]+eyeC[1])/2
def sect(V,y,w=.012,r=.09,zc=None):
    q=V[(abs(V[:,1]-y)<w)&(abs(V[:,0])<r)];return q
bodyv=np.unique(Fb[G=='body']);bodyv=bodyv[bodyv>=0]
off=mhEye-mid*S
P=H*S+off
cy=1.47
qa=sect(P[:11248],cy);qb=sect(Vb[bodyv],cy)
shift=np.array([0,0,(qb[:,2].max()+qb[:,2].min())/2-(qa[:,2].max()+qa[:,2].min())/2])
print('neck ICT z',qa[:,2].min(),qa[:,2].max(),'x',np.ptp(qa[:,0]),'MH z',qb[:,2].min(),qb[:,2].max(),'x',np.ptp(qb[:,0]),'shift',shift)
P+=shift;off=off+shift
# ---------- body, one level of Catmull-Clark
Fbo=Fb[G=='body'];u,i=np.unique(Fbo,return_inverse=True);i=i.reshape(Fbo.shape)
Fq=i-(1 if u[0]<0 else 0);u=u[u>=0]
BV,BF,BW=cc(Vb[u],Fq,Wb[u]);BT=tris(BF)
chest=(BV[:,1]>1.06)&(BV[:,1]<1.345)&(np.abs(BV[:,0])<.17)&(BV[:,2]>.0)&(BW[:,[i for i,n in enumerate(names) if n[:3] in('arm','for','twi','han')]].sum(1)<.35)
def flat(V,T,m,sig):
    a=np.linalg.norm(np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]),axis=1);ar=np.zeros(len(V))
    for k in range(3):np.add.at(ar,T[:,k],a)
    s=np.where((np.abs(V[:,0])<.2)&(V[:,1]>1.0)&(V[:,1]<1.42)&(V[:,2]>-.02))[0];tr=cKDTree(V[s]);out=V.copy()
    idx=np.where(m)[0];d,i=tr.query(V[idx],k=400);w=np.exp(-(d/sig)**2)*ar[s][i];X=V[s][i];c=(X*w[...,None]).sum(1)/w.sum(1,keepdims=True)
    Y=X-c[:,None];C=np.einsum('nk,nki,nkj->nij',w,Y,Y);l,v=np.linalg.eigh(C);n=v[:,:,0];h=((V[idx]-c)*n).sum(1,keepdims=True)
    k=sm(1.06,1.10,V[idx,1])*sm(1.35,1.31,V[idx,1])*sm(.17,.145,np.abs(V[idx,0]));out[idx]-=n*h*k[:,None];return out
sm=lambda e0,e1,x:(lambda t:t*t*(3-2*t))(np.clip((x-e0)/(e1-e0),0,1))
for q_ in range(3):BV=flat(BV,BT,chest,.026)
BN=normals(BV,BT)
# ---------- neck: ICT neck melts into the body's neck
nh=11248;hv=P[:nh].copy();ft=tris(F[:11144]);
chinY=P[z['V'][:9409][:,1].argmin()] [1] if 0 else P[int(corr['chin'])][1]
lowY=hv[:,1].min();cut=1.488
print('chin',chinY,'ICT low',lowY,'neck joint',rest[ix['neck'],1],'cut',cut)
tree=cKDTree(BV);
def closest(p):
    dd,ii=tree.query(p,k=6);w=1/(dd+1e-4)**2;w/=w.sum(1,keepdims=True)
    n=(BN[ii]*w[...,None]).sum(1);n/=np.linalg.norm(n,axis=1,keepdims=True)
    q=BV[ii[:,0]];h=((p-q)*n).sum(1,keepdims=True);return p-n*h,n,(BW[ii]*w[...,None]).sum(1)
sm=lambda e0,e1,x:(lambda t:t*t*(3-2*t))(np.clip((x-e0)/(e1-e0),0,1))
t=1-sm(cut+.006,cut+.042,hv[:,1])
cp,cn,cw=closest(hv)
HN=normals(P[:nh],ft)
okn=(cn*HN).sum(1)>-.2
t=t*np.where(okn,1,0)
hv=hv*(1-t[:,None])+(cp+cn*.0006)*t[:,None]
# skin weights of the head
HW=np.zeros((nh,NB));hd=sm(chinY-.055,chinY+.012,P[:nh,1]-.35*(P[:nh,2]-P[:nh,2].mean()).clip(-1,0)*0)
nw=cw.copy();keep=[ix['neck'],ix['head'],ix['chest'],ix['clavL'],ix['clavR']];m=np.zeros(NB);m[keep]=1;nw*=m;nw/=np.maximum(nw.sum(1,keepdims=True),1e-9)
HW=nw*(1-hd[:,None]);HW[:,ix['head']]+=hd
uu,_=edges(ft)
for _ in range(12):
    Sx=np.zeros_like(HW);np.add.at(Sx,uu[:,0],HW[uu[:,1]]);np.add.at(Sx,uu[:,1],HW[uu[:,0]]);dg=np.bincount(uu.ravel(),minlength=nh)[:,None];N=.5*HW+.5*Sx/np.maximum(dg,1);HW=np.where((dg>0),N,HW)
# clip head below the cut, clip body above it
full=P.copy();full[:nh]=hv
# ---------- output
NECK=.020   # her neck is longer than the base body's: lift the whole head
def up(V):
    V=np.array(V,float);V[:,1]+=NECK*np.maximum(sm(1.504,1.532,V[:,1]),sm(.088,.112,V[:,2])*sm(1.49,1.51,V[:,1]));return V
blob=bytearray();man={'meshes':{},'arrays':{}}
def put(name,arr,dt):
    global blob
    arr=np.ascontiguousarray(arr,dt);
    while len(blob)%4:blob.append(0)
    man['arrays'][name]=[len(blob),arr.size,dt];blob+=arr.tobytes()
def skin4(W):
    i=np.argsort(-W,1)[:,:4];w=np.take_along_axis(W,i,1);w/=w.sum(1,keepdims=True);q=np.round(w*255).astype(int);q[:,0]+=255-q.sum(1);return i.astype(np.uint8),q.astype(np.uint8)
MESH={}
exec(open('shape.py').read())
def mesh(name,V,T,W,uv=None,extra=None,N=None):
    if not name.startswith('h_'):   # everything below the neck takes her proportions
        if name=='top':V=follow_collar(V,True);extra={**extra,'plain':follow_collar(extra['plain'],False)}
        else:V=shape(V,W)
    MESH[name]=(np.array(V,float),np.array(T));put(name+'.p',V,'float32');put(name+'.i',T,'uint32')
    if W is not None:
        i,w=skin4(W);put(name+'.si',i,'uint8');put(name+'.sw',w,'uint8')
    if N is not None:put(name+'.n',np.round(N*32767),'int16')
    if uv is not None:put(name+'.uv',uv,'float32')
    for k,v in(extra or{}).items():put(name+'.'+k,v,'float32')
    print(f'{name:10s} v{len(V)} t{len(T)}',np.round(V.min(0),3),np.round(V.max(0),3))
# one vertex set for the whole head; uv split handled by picking one uv per vertex + duplicating seams
mat=z['M'];vt=z['vt']
groups={'skin':(0,11144),'mouth':(11144,13226),'sock':(13226,14034),'gums':(14034,17006),'teeth':(17006,21496),'eyeL':(21496,23094),'eyeR':(23094,24692),'tear':(24692,25018),'occ':(25048,25304),'lash':(25304,26384)}
ALLW=np.zeros((len(P),NB));ALLW[:nh]=HW;ALLW[nh:,ix['head']]=1
c2=fit['c2'][0];Rm=R.from_rotvec(c2[:3]);D_=c2[6]*10;eye=Rm.inv().apply([0,0,D_])*S+off+[0,NECK,0]   # the front portrait's camera
# hair, skin painting and the tuner work from the unwrapped head, so stage1.npz keeps that one
import midface;unwrapped=full;full=midface.sculpt(full+[0,NECK,0],eye)-[0,NECK,0]
src=[]
for g,(lo,hi) in groups.items():
    f,ftg=F[lo:hi],FT[lo:hi]
    T=tris(f);TT=tris(ftg)
    key=T.astype(np.int64)*100000+TT;uq,inv=np.unique(key,return_inverse=True);vi=uq//100000;ti=uq%100000;T2=inv.reshape(T.shape)
    if g=='skin':
        y=full[vi][:,1];kp=(y[T2]>cut-.004).all(1);T2=T2[kp];uq2,inv=np.unique(T2,return_inverse=True);vi=vi[uq2];ti=ti[uq2];T2=inv.reshape(T2.shape)
    mesh('h_'+g,up(full[vi]),T2,ALLW[vi],vt[ti]);put('h_'+g+'.src',vi,'uint32');src.append(vi)
    if g=='skin':
        # neutral normals smooth across uv seams; blend to body normals at the neck
        n=normals(full[:nh],ft);n=n*(1-t[:,None])+cn*t[:,None];put('h_skin.neck',t[vi],'float32');put('h_skin.nn',np.round(n[vi]/np.linalg.norm(n[vi],axis=1,keepdims=True)*32767),'int16')
# expression deltas, sparse
use=[e for e in en if not e.startswith('Pupil')]
shapes=[];eyek={'L':0,'R':1}
for e in use:
    d=ex[en.index(e)]*S;
    if e.startswith('eyeLook'):   # eyeballs turn by bone, lids follow the shape
        d[21451:24591]=0
    if True:
        d[:nh]*=(1-t)[:,None]
    m=np.abs(d).max(1)>2e-5;i=np.where(m)[0];mx=np.abs(d).max()
    put('x_'+e+'.i',i,'uint16' if len(P)<65536 else 'uint32');put('x_'+e+'.d',np.round(d[i]/mx*32767),'int16');shapes.append([e,float(mx),len(i)])
man['shapes']=shapes;man['nHead']=len(P)
eyec=[(c*S+off+[0,NECK,0]).tolist() for c in eyeC];man['eyes']={'c':eyec,'r':float(eyeR[0]*S)}
np.savez('stage1.npz',BV=BV,BT=BT,BW=BW,BN=BN,full=unwrapped,ft=ft,rest=rest,cut=cut,chinY=chinY,S=S,off=off,HW=HW)
exec(open('clothes.py').read())
import subprocess,sys;subprocess.run([sys.executable,'hair.py'],check=True)
hz=np.load('hair.npz');Y=hz['Y']+[0,NECK,0];lo,hi=Y.min((0,1)),Y.max((0,1));put('hair.p',np.round((Y-lo)/(hi-lo)*65535),'uint16');put('hair.a',np.stack([hz['layer']*255,hz['streak']*255,np.random.default_rng(1).random(len(Y))*255,hz['bang']*255],1),'uint8')
man['hair']={'n':len(Y),'k':Y.shape[1],'lo':lo.tolist(),'hi':hi.tolist(),'clip':(hz['clip']+[0,NECK,0]).tolist(),'clipn':hz['clipn'].tolist()}
exec(open('ao.py').read())
rest=shape_joints(rest);rest[ix['head'],1]+=NECK
man['cam']={'pos':eye.tolist(),'up':Rm.inv().apply([0,1,0]).tolist(),'fwd':Rm.inv().apply([0,0,-1]).tolist(),'focal':float(np.exp(c2[3])*D_),'cx':float(c2[4]*100),'cy':float(-c2[5]*100),'w':899,'h':1123}
man['bones']=[[n,int(p),np.round(r,5).tolist()] for n,p,r in zip(names,b['par'],rest)]
open('../app/assets/claudia.bin','wb').write(blob);json.dump(man,open('../app/assets/claudia.json','w'),separators=(',',':'));print('bin MB',len(blob)/1e6)
