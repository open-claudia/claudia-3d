import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from scipy.interpolate import splprep,splev
from scipy.spatial import cKDTree
from meshlib import *
z=np.load('ict.npz');s=np.load('stage1.npz');P=s['full'][:11248];T=tris(z['F'][:11144]);TT=tris(z['FT'][:11144]);vt=z['vt'];N=normals(P,T)
co=np.load('corr.npz');S,off=float(s['S']),s['off'];LM=np.full((468,3),np.nan);LM[co['g']]=(co['p']+co['d'])*S+off
rng=np.random.default_rng(11);W=2048
print('uv',vt[np.unique(TT)].min(0),vt[np.unique(TT)].max(0))
PM=np.zeros((W,2*W,3),np.float32);PC=np.zeros((W,2*W,3),np.float32);_en=list(z['en']);Pc=P-.055*z['ex'][_en.index('jawOpen')][:11248].astype(float)*S;NM=np.zeros((W,2*W,3),np.float32);HM=np.zeros((W,2*W),bool)
uv=vt.copy();uv[:,1]=1-uv[:,1];uv=uv*W-.5
for t,tt in zip(T,TT):
    q=uv[tt];a,b=np.floor(q.min(0)).astype(int)-1,np.ceil(q.max(0)).astype(int)+1
    a=np.maximum(a,0);b=np.minimum(b,[2*W-1,W-1])
    if (b<=a).any():continue
    x,y=np.meshgrid(np.arange(a[0],b[0]+1),np.arange(a[1],b[1]+1));d=(q[1,1]-q[2,1])*(q[0,0]-q[2,0])+(q[2,0]-q[1,0])*(q[0,1]-q[2,1])
    if abs(d)<1e-9:continue
    u=((q[1,1]-q[2,1])*(x-q[2,0])+(q[2,0]-q[1,0])*(y-q[2,1]))/d;v=((q[2,1]-q[0,1])*(x-q[2,0])+(q[0,0]-q[2,0])*(y-q[2,1]))/d;w=1-u-v
    e=-.6/np.sqrt(abs(d)) if abs(d)>1 else -.6
    m=(u>=e)&(v>=e)&(w>=e);
    if not m.any():continue
    B=np.stack([u,v,w],-1)[m];PM[y[m],x[m]]=B@P[t];PC[y[m],x[m]]=B@Pc[t];NM[y[m],x[m]]=B@N[t];HM[y[m],x[m]]=1
print('coverage',HM.mean())
# --- layers painted face-on
Q=3000;SP=.24;X0,Y0=-SP/2,1.775
px=lambda p:np.c_[(p[:,0]-X0)/SP*Q,(Y0-p[:,1])/SP*Q];mm=Q/SP/1000
def closed(ids,k=160,s_=0):
    q=px(LM[ids]);q=np.r_[q,q[:1]];tck,_=splprep(q.T,s=s_,per=1);return np.stack(splev(np.linspace(0,1,k),tck),1)
def openc(ids,k=80):
    q=px(LM[ids]);tck,_=splprep(q.T,s=30,k=3);return np.stack(splev(np.linspace(0,1,k),tck),1)
lip=Image.new('L',(Q,Q));lo=closed([61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]);ImageDraw.Draw(lip).polygon([tuple(p) for p in lo],fill=255);lip=lip.filter(ImageFilter.GaussianBlur(.75*mm))
seam=Image.new('L',(Q,Q));se=openc([61,78,80,82,13,312,310,308,291]);ImageDraw.Draw(seam).line([tuple(p) for p in se],fill=255,width=int(1.0*mm));seam=seam.filter(ImageFilter.GaussianBlur(.6*mm))
brow=Image.new('L',(Q,Q));bd=ImageDraw.Draw(brow);soft=Image.new('L',(Q,Q));sd=ImageDraw.Draw(soft)
for up,dn in(([107,66,105,63,70],[55,65,52,53,46]),([336,296,334,293,300],[285,295,282,283,276])):
    U,D=openc(up),openc(dn);sg=-1 if up[0]==107 else 1
    mid=(U+D)/2;hw=(D-U)/2;ln_=mid[0]+(mid[-1]-mid[0])*np.linspace(0,1,80)[:,None];mid=mid*.72+ln_*.28+[0,.6*mm]
    prof=np.interp(np.linspace(0,1,80),[0,.08,.35,.7,1],[.62,1.0,1.08,.80,.16])[:,None]
    U,D=mid-hw*prof,mid+hw*prof
    sd.polygon([tuple(p) for p in np.r_[U,D[::-1]]],fill=150)
    for _ in range(760):
        t=rng.beta(1.15,1.25);k=min(int(t*79),78);h=rng.random();p=U[k]*(1-h)+D[k]*h;tg=mid[k+1]-mid[k];tg/=np.linalg.norm(tg)+1e-9
        ang=np.interp(t,[0,.25,.6,1],[1.25,.75,.3,.05])*(1 if h>.45 else .35)+rng.normal(0,.13)
        dr=np.array([tg[0],tg[1]])*np.cos(ang)+np.array([0,-1.])*np.sin(ang);ln=np.interp(t,[0,.3,1],[4.2,6.2,5.])*mm*rng.uniform(.75,1.15)
        pts=[p+dr*ln*a+np.array([0,.10*ln*a*a]) for a in np.linspace(0,1,6)]
        for a in range(5):bd.line([tuple(pts[a]),tuple(pts[a+1])],fill=int(rng.uniform(170,255)*(1-.13*a)),width=max(1,int(.26*mm*(1-.14*a)+.5)))
brow=brow.filter(ImageFilter.GaussianBlur(.07*mm));soft=soft.filter(ImageFilter.GaussianBlur(1.3*mm))
# freckles: denser over the nose bridge and upper cheeks
fr=Image.new('L',(Q,Q));fd=ImageDraw.Draw(fr);nose=px(LM[[5]])[0]
n=0
while n<1500:
    p=np.array([rng.normal(0,.036)+0,rng.normal(LM[5,1]-.004,.019)]);q=px(np.array([[p[0],p[1],0]]))[0]
    dens=np.exp(-((abs(p[0])-.024)/.026)**2)
    if rng.random()>dens*.9+.12:continue
    r=rng.lognormal(-.75,.42)*mm*.86;r=min(r,1.25*mm);a=rng.uniform(.8,1.25);fd.ellipse((q[0]-r*a,q[1]-r/a,q[0]+r*a,q[1]+r/a),fill=int(rng.uniform(60,190)));n+=1
for _ in range(420):
    q=rng.uniform([Q*.12,Q*.18],[Q*.88,Q*.97]);r=rng.uniform(.22,.55)*mm;fd.ellipse((*(q-r),*(q+r)),fill=int(rng.uniform(35,110)))
fr=fr.filter(ImageFilter.GaussianBlur(.22*mm))
ey=Image.new('L',(Q,Q));ed=ImageDraw.Draw(ey)
for up,dn in(([33,246,161,160,159,158,157,173,133],[33,7,163,144,145,153,154,155,133]),([362,398,384,385,386,387,388,466,263],[362,382,381,380,374,373,390,249,263])):
    ed.line([tuple(p) for p in openc(up)],fill=255,width=int(1.2*mm));ed.line([tuple(p) for p in openc(dn)],fill=90,width=int(1.0*mm))
lid=ey.filter(ImageFilter.GaussianBlur(3.2*mm));ey=ey.filter(ImageFilter.GaussianBlur(.55*mm))
L={k:np.asarray(v,np.uint8) for k,v in dict(lip=lip,seam=seam,brow=brow,soft=soft,fr=fr,ey=ey,lid=lid).items()}
y,x=np.where(HM);p=PM[y,x];nz=NM[y,x][:,2]
cx=np.clip((p[:,0]-X0)/SP*Q,0,Q-2);cy=np.clip((Y0-p[:,1])/SP*Q,0,Q-2)
def samp(k):
    a=L[k];i,j=cy.astype(int),cx.astype(int);fy,fx=cy-i,cx-j
    return (a[i,j]*(1-fy)*(1-fx)+a[i+1,j]*fy*(1-fx)+a[i,j+1]*(1-fy)*fx+a[i+1,j+1]*fy*fx)/255.
face=np.clip((nz+.05)/.25,0,1)*(p[:,2]>.05)
sm=lambda e0,e1,v:(lambda t:t*t*(3-2*t))(np.clip((v-e0)/(e1-e0),0,1))
base=np.array([229,190,171.])/255;col=np.tile(base,(len(p),1))
def mix(c,a):
    global col
    a=np.clip(a,0,1)[:,None];col=col*(1-a)+np.array(c)/255*a
g=lambda c,r:np.exp(-(((p-np.array(c))/np.array(r))**2).sum(1))
ck=LM[[50,280]];nt=LM[4]
for c in ck:mix((222,146,130),.26*g(c+[0,-.004,-.004],(.022,.017,.03)))
mix((218,138,122),.22*g(nt,(.013,.013,.02)));mix((214,150,140),.22*g(LM[[199]][0],(.018,.012,.03)))
ears=sm(.080,.092,np.abs(p[:,0]))*sm(1.575,1.60,p[:,1])*sm(1.70,1.68,p[:,1])*sm(.075,.05,p[:,2]);mix((222,140,122),ears*.35)
blot=.5+.5*np.sin(p[:,0]*170+2*np.sin(p[:,1]*140))*np.sin(p[:,1]*190+1.7*np.sin(p[:,2]*150));mix((222,170,152),.12*blot*sm(1.52,1.56,p[:,1]))
mix((112,66,58),.80*samp('lid')*face)
mix((170,98,62),.60*samp('fr')*face*(1-samp('lip')))
mouthy=samp('lip')*(p[:,2]>LM[61,2]-.022)*np.where(nz>-.6,1,1)
mix((184,98,90),.86*mouthy);mix((120,42,44),.55*samp('seam')*(p[:,2]>LM[61,2]-.02))
mix((58,42,38),.62*samp('soft')*face);mix((20,15,15),.88*samp('brow')*face)
mix((66,38,36),.62*samp('ey')*face)
exec(open('photo.py').read())
# scalp goes dark under the hair
phi=np.degrees(np.abs(np.arctan2(p[:,0],p[:,2]-.022)));line=np.interp(phi,[0,25,45,62,78,95,120,150,180],[1.728,1.727,1.716,1.690,1.655,1.640,1.605,1.590,1.585])
print('brow px',LM[[70,107,336,300,46]],L['brow'].max(),L['soft'].max(),samp('brow').max());cap=sm(-.004,.006,p[:,1]-line)*(1-ears);mix((22,18,20),.94*cap)
im=np.zeros((W,2*W,3),np.float32);im[:]=base;im[y,x]=col
def dil(a,m,n=6):
    a=a.copy();m=m.copy()
    for _ in range(n):
        for d in((0,1),(0,-1),(1,0),(-1,0)):
            r=np.roll(m,d,(0,1))&~m;a[r]=np.roll(a,d,(0,1))[r];m|=r
    return a
Image.fromarray((dil(im,HM)*255).astype(np.uint8)).save('../app/assets/skin.jpg',quality=92,subsampling=0)
# roughness (R), pores and lip lines as height (G), thin places that glow (B)
no=rng.random((W,2*W));no=np.asarray(Image.fromarray((no*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.9)),np.float32);no=(no-no.mean())/no.std()
lipl=np.sin(p[:,0]*5200+3*np.sin(p[:,1]*600))*.5
r=.50-.10*g(nt+[0,.01,0],(.012,.03,.03))-.05*g(LM[9],(.03,.02,.04))+.03*no[y,x]*.4;r=r*(1-mouthy)+.44*mouthy;r=np.where(cap>.5,.8,r)
h=.5+.11*no[y,x]*(1-mouthy)+.10*lipl*mouthy+.25*samp('brow')*face
thin=np.clip(ears*.9+.5*g(nt,(.012,.012,.016)),0,1)
im=np.zeros((W,2*W,3),np.float32);im[:]=(.5,.5,0);im[y,x]=np.stack([r,h,thin],1);Image.fromarray((np.clip(dil(im,HM),0,1)*255).astype(np.uint8)).resize((W,W//2),Image.LANCZOS).save('../app/assets/skin2.jpg',quality=88)
print('base',base)
m=z['F'][25304:26384];ft=z['FT'][25304:26384];q=vt[np.unique(ft[ft>=0])];print('lash uv',q.min(0),q.max(0));print(vt[ft[:6]].round(3).tolist());print(z['V'][m[:6]].round(2).tolist())
