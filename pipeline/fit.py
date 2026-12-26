import numpy as np,json
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
z=np.load('ict.npz');V=z['V'].astype(float);ids=z['ids'].astype(float);en=list(z['en']);ex=z['ex'].astype(float)
li=np.array(json.load(open('fk/FaceXModel/vertex_indices.json'))['idx_to_landmark_verts'])
print('blinkL mean x',V[np.abs(ex[en.index('eyeBlink_L')]).sum(1)>.2].mean(0)); print('lm0',V[li[0]],'lm36',V[li[36]],'lm8',V[li[8]])
mp=[127,234,93,132,58,172,150,176,152,400,379,397,288,361,323,454,356, 70,63,105,66,107,336,296,334,293,300, 168,197,5,4,75,97,2,326,305, 33,160,158,133,153,144,362,385,387,263,373,380, 61,39,37,0,267,269,291,405,314,17,84,181,78,82,13,312,308,317,14,87]
assert len(mp)==68
w=np.ones(68);w[:17]=.35;w[8]=1;w[17:27]=.6;w[36:48]=1.6;w[48:]=1.5;w[27:36]=1.3
P0=V[li];D=ids[:,li]
views=[('front',1.0),('q1',.5),('q2',.5)]
L=[np.load(f'lm_{n}.npy')[mp][:,:2]*[1,-1] for n,_ in views]
MI=[16-i for i in range(17)]+[26-i for i in range(10)]+[27,28,29,30,35,34,33,32,31,45,44,43,42,47,46,39,38,37,36,41,40,54,53,52,51,50,49,48,59,58,57,56,55,64,63,62,61,60,67,66,65]
f=L[0];th=np.arctan2(*(f[45]-f[36])[::-1]);c0=(f[36]+f[45])/2;rt=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]);g=(f-c0)@rt;m=g[MI]*[-1,1];g=(g+m)/2;L[0]=g@rt.T+c0
sc=[l[:,0].std() for l in L];nid=60
def un(x):
    a=x[:nid];return a,x[nid:].reshape(-1,7)
def proj(p,c):
    q=R.from_rotvec(c[:3]).apply(p); s=np.exp(c[3]); f=c[6]
    return (q[:,:2]*s/(1-q[:,2:]/ (f*10)))+c[4:6]*100
def res(x):
    a,c=un(x);p=P0+np.tensordot(a,D[:nid],1);r=[]
    for (n,k),l,cc,s in zip(views,L,c,sc):
        ww=w.copy()
        if n!='front': ww[:17]=0
        e=proj(p,cc)-l
        if n=='front':
            t=np.gradient(l[:17],axis=0);t/=np.linalg.norm(t,axis=1,keepdims=True);e[:17]-=t*(e[:17]*t).sum(1,keepdims=True)
        r.append((e/s*k*ww[:,None]*60).ravel())
    return np.concatenate(r+[a*LAM,(c[:,6]-9)*3])
LAM=2.2
x0=np.zeros(nid)
cs=[]
for (n,_),l in zip(views,L):
    s=l[:,0].std()/P0[:,0].std();cs.append([0,-.3 if n!='front' else 0,0,np.log(s),*(l.mean(0)-P0[:,:2].mean(0)*s)/100,9])
best=None
for sg in(-1,):
    x=np.concatenate([x0,np.array(cs).ravel()]);
    for k in(1,2):x[nid+7*k+1]=sg*.4
    r=least_squares(res,x,max_nfev=40)
    print(sg,r.cost)
    if best is None or r.cost<best.cost:best=r
a,c=un(best.x);print('ids',np.round(a[:20],2),'max',abs(a).max());print(np.round(c,2))
p=P0+np.tensordot(a,D[:nid],1)
print('px err front',np.abs(proj(p,c[0])-L[0]).mean(0),'face w',np.ptp(L[0][:,0]))
np.savez('fit.npz',a=a,c=c)
from PIL import Image,ImageDraw
im=Image.open('crop_front.png');d=ImageDraw.Draw(im)
full=V+np.tensordot(a,ids[:nid],1);q=proj(full[:9409],c[0])
for x,y in q[::2]:d.point((x,-y),fill=(0,255,255))
for (x,y),(u,v) in zip(proj(p,c[0]),L[0]):d.ellipse((x-3,-y-3,x+3,-y+3),fill=(255,0,0));d.line((x,-y,u,-v),fill=(255,255,0),width=2)
im.save('fitv.png')
# symmetric leftover error in model space, front view
e=(L[0]-proj(p,c[0]))/np.exp(c[0][3]);e=(e+e[MI]*[-1,1])/2;e[:17]=0;e[17:27]*=.5
pm=(p+p[MI]*[-1,1,1])/2
np.savez('corr.npz',p=p,d=np.c_[e,np.zeros(68)],chin=li[8])
