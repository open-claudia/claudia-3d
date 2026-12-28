import numpy as np,json
from mocap import *
b=np.load('stage1.npz');TB=list(mp.keys())
def yaw(r):  # heading of a rotation's +Z
    f=r.apply([0,0,1.]);return np.arctan2(f[:,0],f[:,2])
def load(f,a=None,z=None):
    D,root,sc=retarget(f'cmu/data/{int(f[:-3]):03d}/{f}.bvh');s=slice(a,z);return {k:v[s] for k,v in D.items()},root[s]
def turn(D,root,y):
    q=R.from_euler('y',-y);return {k:q*v for k,v in D.items()},q.apply(root)
def qarr(D):return np.stack([D[k].as_quat() for k in TB],1)
def fromq(q):return {k:R.from_quat(q[:,i]/np.linalg.norm(q[:,i],axis=1,keepdims=True)) for i,k in enumerate(TB)}
def cont(q):
    q=q.copy()
    for t in range(1,len(q)):
        s=np.sign((q[t]*q[t-1]).sum(1));s[s==0]=1;q[t]*=s[:,None]
    return q
def loop(D,root,n):
    """fold the last n frames onto the first n"""
    q=cont(qarr(D));m=len(q)-n;w=np.linspace(0,1,n+2)[1:-1][:,None,None];h=q[:n].copy();tl=q[m:];s=np.sign((h*tl).sum(2,keepdims=True));s[s==0]=1
    h=tl*s*(1-w)+h*w;r0=root[m:]*(1-w[:,0])+root[:n]*w[:,0];q=np.concatenate([h,q[n:m]]);return fromq(q),np.concatenate([r0,root[n:m]])
def ground(D,root,smooth=9):
    P=fk(D,root);f=[ix['footL'],ix['footR'],ix['toeL'],ix['toeR']];low=(P[:,f,1]-rest[f,1]).min(1);base=np.percentile(low,20);root=root-[0,base,0]
    e=np.maximum(-(low-base),0);k=np.hanning(smooth+2)[1:-1];k/=k.sum();e=np.convolve(np.pad(e,smooth//2,'edge'),k,'valid');root[:,1]+=e;return root
out={}
def add(name,D,root,lp,speed=0):
    root=ground(D,root);out[name]=(D,root,lp,speed);print(name,len(root),'hipY',root[:,1].min().round(3),root[:,1].max().round(3),'sp',round(speed,3))
def center(D,root,y=None):
    a=yaw(D['hips']);y=np.arctan2(np.sin(a).mean(),np.cos(a).mean()) if y is None else y
    D,root=turn(D,root,y);root=root-root.mean(0)*[1,0,1];return D,root
D,r=load('113_21',5,335);D,r=center(D,r);D,r=loop(D,r,24);add('idle',D,r,1)
# walk: the best repeating stride on a straight stretch
D,r=load('91_23');v=np.gradient(r[:,[0,2]],axis=0)*30;ke=np.ones(31)/31;v=np.stack([np.convolve(np.pad(v[:,c],15,'edge'),ke,'valid') for c in(0,1)],1);sp=np.linalg.norm(v,axis=1);hd=np.unwrap(np.arctan2(v[:,0],v[:,1]));q=cont(qarr(D));best=(9,)
for i in range(20,len(r)-80):
    for L_ in range(28,66):
        s_=slice(i,i+L_+8)
        if sp[s_].min()<.55 or np.ptp(hd[s_])>.35:continue
        c=np.abs(q[i:i+8]-q[i+L_:i+L_+8]).mean()*30+abs(hd[i+L_]-hd[i])*.4
        if c<best[0]:best=(c,i,L_)
print('walk',best);c,i,L_=best;D={k:x[i:i+L_+8] for k,x in D.items()};r=r[i:i+L_+8];y=hd[i:i+L_].mean();D,r=turn(D,r,y);vel=(r[L_]-r[0])/L_;r=r-vel*[1,0,1]*np.arange(len(r))[:,None];r-=r.mean(0)*[1,0,1];D,r=loop(D,r,8);add('walk',D,r,1,float(vel[2]*30))
D,r=load('113_04',4,240);D,r=center(D,r);D,r=loop(D,r,18);add('dance',D,r,1)
D,r=load('93_03',18,98);D,r=center(D,r);qq=cont(qarr(D));cc=[(np.abs(qq[a:a+5]-qq[a+L:a+L+5]).mean(),a,L) for a in range(0,30) for L in range(24,48) if a+L+6<len(qq)];c,a,L=min(cc);print('charleston',c,a,L)
vv=(r[a+L]-r[a])/L;r=r-vv*[1,0,1]*np.arange(len(r))[:,None];D={k:x[a:a+L+5] for k,x in D.items()};r=r[a:a+L+5];r=r-r.mean(0)*[1,0,1];D,r=loop(D,r,5);add('charleston',D,r,1)
D,r=load('18_08',270,450);D,r=center(D,r);D,r=loop(D,r,14);add('talk',D,r,1)
D,r=load('141_16');D,r=center(D,r);add('wave',D,r,0)
for f_ in('113_16','111_25'):
    A,ra=load(f_);PP=fk(A,ra);print(f_,'hands',np.round((PP[::6,[ix['handL'],ix['handR']],1]).max(1),2).tolist(),'clav',np.round(PP[::6,ix['armL'],1]-PP[::6,ix['chest'],1],3).tolist())
D,r=load('113_16',10,170);D,r=center(D,r);add('shrug',D,r,0)
D,r=load('113_02');D,r=center(D,r,yaw(D['hips'])[:5].mean());add('bow',D,r,0)
LOW=['hips','thighL','shinL','footL','toeL','thighR','shinR','footR','toeR']
def stand(n):   # keep the arms and spine of a gesture, stand on the idle's legs
    D,r,lp,sp=out[n];I,ri=out['idle'][:2];m=len(r);y=I['hips'][:m]
    D=dict(D);D.update({k:I[k][:m] for k in LOW});out[n]=(D,ri[:m],lp,sp)
stand('wave');stand('shrug')
blob=bytearray();man={'bones':TB,'clips':{}}
P=[names[par[ix[k]]] if par[ix[k]]>=0 else None for k in TB];P=[p.replace('twist','fore') if p else p for p in P]
for n,(D,r,lp,sp) in out.items():
    q=np.stack([(D[k] if p is None else D[p].inv()*D[k]).as_quat() for k,p in zip(TB,P)],1);q=cont(q)
    o=len(blob);blob+=np.round(q*32767).astype('<i2').tobytes();o2=len(blob);blob+=r.astype('<f4').tobytes()
    man['clips'][n]=dict(n=len(r),q=o,r=o2,loop=lp,speed=sp)
# finger curl axes
ax={}
for s in'LR':
    pn=np.cross(rest[ix['f21'+s]]-rest[ix['hand'+s]],rest[ix['f51'+s]]-rest[ix['hand'+s]]);pn/=np.linalg.norm(pn);pn*=-1 if s=='L' else 1  # +curl must close the fingers toward the palm, so pn points at the palm
    for f in range(1,6):
        for k in(1,2,3):
            a=rest[ix[f'f{f}{min(k+1,3)}{s}']]-rest[ix[f'f{f}{min(k,2)}{s}']];c=np.cross(a/np.linalg.norm(a),pn);ax[f'f{f}{k}{s}']=np.round(c/np.linalg.norm(c),4).tolist()
man['curl']=ax
open('../app/assets/motion.bin','wb').write(blob);json.dump(man,open('../app/assets/motion.json','w'));print(len(blob)/1e3,'KB')
