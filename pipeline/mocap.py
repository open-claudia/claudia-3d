import numpy as np,glob
from scipy.spatial.transform import Rotation as R
b=np.load('body.npz');names=list(b['names']);rest=b['rest'];par=b['par'];ix={n:i for i,n in enumerate(names)}
def bvh(p):
    J=[];P=[];O=[];st=[];L=open(p).read().split('\n');end=False
    for i,l in enumerate(L):
        s=l.split()
        if not s:continue
        if s[0] in('ROOT','JOINT'):J.append(s[1]);P.append(st[-1] if st else -1);st.append(len(J)-1)
        elif s[0]=='End':J.append(J[st[-1]]+'_end');P.append(st[-1]);st.append(len(J)-1)
        elif s[0]=='OFFSET':O.append([float(x) for x in s[1:]])
        elif s[0]=='}':st.pop()
        elif s[0]=='MOTION':break
    M=np.array([x.split() for x in L[i+3:] if x.strip()],float)
    M=np.concatenate([M[:1],M[1::4]]) # 30 fps
    n=len(M);Q=[];X=np.zeros((n,len(J),3));c=3
    for j,nm in enumerate(J):
        if nm.endswith('_end'):r=R.identity(n)
        else:r=R.from_euler('ZYX',M[:,c:c+3],degrees=True);c+=3
        if P[j]<0:Q.append(r);X[:,j]=M[:,:3]
        else:Q.append(Q[P[j]]*r);X[:,j]=X[:,P[j]]+Q[P[j]].apply(np.tile(O[j],(n,1)))
    return J,Q,X
mp={'hips':'Hips','spine':'LowerBack','spine1':'Spine','chest':'Spine1','neck':'Neck1','head':'Head'}
for a,s in(('Left','L'),('Right','R')):mp.update({'clav'+s:a+'Shoulder','arm'+s:a+'Arm','fore'+s:a+'ForeArm','hand'+s:a+'Hand','thigh'+s:a+'UpLeg','shin'+s:a+'Leg','foot'+s:a+'Foot','toe'+s:a+'ToeBase'})
child={}
for s in'LR':child.update({'arm'+s:'fore'+s,'fore'+s:'hand'+s,'thigh'+s:'shin'+s,'shin'+s:'foot'+s,'foot'+s:'toe'+s})
def align(a,c):
    a=a/np.linalg.norm(a);c=c/np.linalg.norm(c);v=np.cross(a,c);s=np.linalg.norm(v);return R.from_rotvec(v/max(s,1e-9)*np.arctan2(s,a@c))
def retarget(p):
    J,Q,X=bvh(p);j={n:i for i,n in enumerate(J)};n=len(X)-1
    D={}
    for b_,s in mp.items():
        A=R.identity()
        if b_ in child:
            A=align(rest[ix[child[b_]]]-rest[ix[b_]],X[0,j[mp[child[b_]]]]-X[0,j[s]])
        if b_[:4]=='hand':A=Afore[b_[-1]]
        if b_[:4]=='fore':Afore[b_[-1]]=A
        D[b_]=Q[j[s]][1:]*Q[j[s]][0].inv()*A
    leg=lambda P,h,k,f:np.linalg.norm(P[h]-P[k])+np.linalg.norm(P[k]-P[f])
    sc=leg(rest,ix['thighL'],ix['shinL'],ix['footL'])/leg(X[0],j['LeftUpLeg'],j['LeftLeg'],j['LeftFoot'])
    root=X[1:,0]*sc
    return D,root,sc
Afore={}
def fk(D,root):
    n=len(root);P=np.zeros((n,len(names),3));G={}
    for i,b_ in enumerate(names):
        q=par[i]
        if b_ in D:G[b_]=D[b_]
        elif b_[:5]=='twist':G[b_]=D['fore'+b_[-1]]
        else:G[b_]=G[names[q]]
        P[:,i]=root if q<0 else P[:,q]+G[names[q]].apply(np.tile(rest[i]-rest[q],(n,1)))
    return P
if __name__=='__main__':
    from PIL import Image,ImageDraw
    fs=sorted(glob.glob('cmu/data/*/*.bvh'));W=150;H=190;N=12
    im=Image.new('RGB',(W*N,H*len(fs)),'white');d=ImageDraw.Draw(im)
    for r,f in enumerate(fs):
        D,root,sc=retarget(f);P=fk(D,root);n=len(P)
        d.text((4,r*H+2),f"{f[-10:-4]} {n/30:.1f}s sc{sc:.3f}",fill=(200,0,0))
        for k in range(N):
            t=int(k*(n-1)/(N-1));q=P[t]-P[t,0]*[1,0,1]
            u=k*W+W/2+q[:,0]*80+q[:,2]*25;v=(r+1)*H-12-q[:,1]*90
            for i in range(1,len(names)):
                c=(0,90,220) if names[i][-1]=='L' else (220,60,0) if names[i][-1]=='R' else (0,0,0)
                d.line((u[i],v[i],u[par[i]],v[par[i]]),fill=c,width=2)
            d.text((k*W+4,(r+1)*H-12),f"{t}",fill=(90,90,90))
    im.save('moc.png');print(im.size)
