import numpy as np
rng=np.random.default_rng(3)
J=lambda n:rest[ix[n]]
V0=BV;T0=BT;W0=BW;N0=BN
def nearest(p,k=4):
    dd,ii=tree.query(p,k=k);w=1/(dd+1e-4)**2;w/=w.sum(1,keepdims=True);return ii,w
def push(V,gap,it=1):
    ii,w=nearest(V);n=(N0[ii]*w[...,None]).sum(1);n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9;q=(V0[ii]*w[...,None]).sum(1)
    h=((V-q)*n).sum(1);g=np.broadcast_to(gap,h.shape);return V+n*np.maximum(g-h,0)[:,None]
def nz3(p,f,s=0):
    p=p*f;return (np.sin(p[:,0]*1.7+s+1.3*np.sin(p[:,1]*1.1+s))+np.sin(p[:,1]*2.1+1.7*np.sin(p[:,2]*1.3+s*2))+np.sin(p[:,2]*1.9+1.1*np.sin(p[:,0]*1.5-s)))/3
ax=np.abs(V0[:,0]);y=V0[:,1];zz=V0[:,2];front=sm(-.01,.03,zz)
# ---- her outfit on the reference sheet: ribbed white crop tank, black high-waisted shorts, ribbed socks, platform sneakers
# sizes in metres; scoring/tune_clothes.py fits them to the sheet and writes tuned_clothes.json
CLOTH={'neck_rx':.077,'neck_ry':.076,'neck_yc':1.505,'neck_back_ry':.060,'neck_p':2.1,'arm_cx':.195,'arm_rx':.083,'arm_ry':.135,'arm_y':1.41,'arm_p':2.8,'tank_hem':1.185,'tank_ease':.0030,
 'waist_side':1.135,'waist_dip':.045,'leg_in':.862,'leg_rise':.040,'sock_top':.268,'trouser_hem':.175,'jacket_hem':1.150,'bind_w':.0135}
import os as _os
_tp=_os.environ.get('CLOTHES_JSON','../scoring/tuned_clothes.json')
if 'CLOTH_SET' in globals():CLOTH.update(CLOTH_SET)
elif _os.path.exists(_tp):CLOTH.update(json.load(open(_tp))['geometry'])
def finer(V,T,A,smooth=1):
    """split every triangle in four"""
    e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1);u,i=np.unique(e,axis=0,return_inverse=True);i=i.ravel()+len(V);m=len(T);a,b,c=i[:m],i[m:2*m],i[2*m:]
    V=np.r_[V,(V[u[:,0]]+V[u[:,1]])/2];A=np.r_[A,(A[u[:,0]]+A[u[:,1]])/2]
    T=np.concatenate([np.c_[T[:,0],a,c],np.c_[a,T[:,1],b],np.c_[c,b,T[:,2]],np.c_[a,b,c]]);return lap(V,T,smooth,.5),T,A
def rim(V,T,l,th=.0024,back=.006):
    """fold the edge of the cloth under, welded to it, so it shades as one soft turn"""
    n=normals(V,T)[l];p=V[l];t=np.roll(p,-1,0)-np.roll(p,1,0);t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-9;e=np.cross(t,n)
    nb=np.zeros_like(V);e_,_=edges(T);np.add.at(nb,e_[:,0],V[e_[:,1]]-V[e_[:,0]]);np.add.at(nb,e_[:,1],V[e_[:,0]]-V[e_[:,1]])
    if (e*nb[l]).sum()>0:e=-e
    R=[p+e*.0007-n*th*.3,p+e*.0004-n*th*.75,p-e*back-n*th];m=len(l);o=len(V);q=np.concatenate([np.array(l)[None],o+np.arange(3*m).reshape(3,m)]);i,j=np.meshgrid(np.arange(3),np.arange(m),indexing='ij')
    F=np.stack([q[i,j],q[i+1,j],q[i+1,(j+1)%m],q[i,(j+1)%m]],-1).reshape(-1,4);t_=tris(F);X=np.concatenate([V]+R)
    if (normals(X,t_)[l]*n).sum()<0:t_=t_[:,::-1]
    return R,t_
def even(V,T,it=40):
    V=V.copy()
    for l in loops(T):
        if len(l)>30:
            for _ in range(it):V[l]=V[l]*.5+(np.roll(V[l],1,0)+np.roll(V[l],-1,0))*.25
    return V
def todist(V,l):
    p=V[l];q=np.concatenate([p*(1-k)+np.roll(p,-1,0)*k for k in(0,.25,.5,.75)]);return cKDTree(q).query(V)[0]
def along(V,l):
    """length along the edge l at the point of it nearest each vertex; measured from its lowest or rearmost point"""
    p=V[l];k=np.argmin(p[:,1] if np.abs(p[:,0]).min()>.05 else p[:,2]);p=np.roll(p,-k,0);d=np.r_[0,np.cumsum(np.linalg.norm(np.roll(p,-1,0)-p,axis=1))];q=np.concatenate([p*(1-f)+np.roll(p,-1,0)*f for f in(0,.25,.5,.75)]);s=np.concatenate([d[:-1]*(1-f)+d[1:]*f for f in(0,.25,.5,.75)]);dd,i=cKDTree(q).query(V);return dd,s[i]
def cling(V,gap,k):
    """pull cloth that stands off the skin back to it, by k per vertex"""
    ii,w=nearest(V);n=(N0[ii]*w[...,None]).sum(1);n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9;h=((V-(V0[ii]*w[...,None]).sum(1))*n).sum(1);return V-n*(np.maximum(h-gap,0)*k)[:,None]
def fit_neck(V,photo_):
    """fitNeck in app/claudia.js: the page reshapes the skin of the collar, one way with the photo face and another without"""
    V=V.copy();x,y,z=V.T.copy();on=(y>=1.435)&(y<=1.565)
    if photo_:z=np.where(on,z-.023*sm(1.435,1.501,y)*sm(1.565,1.539,y)*sm(-.022,.055,z)*(1-sm(.071,.104,z))*(1-sm(.032,.077,np.abs(x))),z)
    c=(.045 if photo_ else .065)-.048;o=V[:,2]-.015;d=np.hypot(x,o);b=np.where(on,sm(1.445,1.504,y)*(1-sm(1.518,1.544,y))*(1-sm(.074,.128,d))*(1-sm(.074,.097,V[:,2])),0);k=(.048+np.maximum(0,1.504-y)*(.32+.68*sm(.05,.092,d)))/np.maximum(d,.001)
    X=x+b*(x*k-x);side=np.abs(X);X=X+np.where(on,np.sign(X)*.028*np.exp(-((y-1.498)/.017)**2)*sm(.022,.052,side)*(1-sm(.05,.11,side))*(1-sm(.074,.097,V[:,2])),0)
    if photo_:   # neckSide in app/claudia.js
        side=np.abs(X);Y=[1.470,1.495,1.502,1.511,1.520,1.529,1.539,1.556];d_=np.where(X>0,np.interp(y,Y,[0,-.003,0,-.002,-.0015,-.002,-.007,0]),np.interp(y,Y,[0,.011,.014,.013,.011,.007,.004,0]))
        X=X+np.where(on,np.sign(X)*d_*sm(.022,.048,side)*(1-sm(.07,.12,side))*(1-sm(.074,.097,V[:,2])),0)
    return np.c_[X,y,z+b*(c+o*k-z)]
def fair(V,T,w=.012,reach=.022):
    """iron small steps out of the cut edges: smooth each edge over w metres and ease the cloth beside it along"""
    from scipy.ndimage import gaussian_filter1d
    V=V.copy()
    for l in loops(T):
        if len(l)<=30 or np.ptp(V[l][:,1])<.03:continue
        p=V[l];step=np.linalg.norm(np.roll(p,-1,0)-p,axis=1).mean();q=gaussian_filter1d(p,w/step,axis=0,mode='wrap');q=2*q-gaussian_filter1d(q,w/step,axis=0,mode='wrap');dd,ii=cKDTree(p).query(V,k=6);wt=1/(dd+1e-4)**2;wt/=wt.sum(1,keepdims=True);V=V+((q-p)[ii]*wt[...,None]).sum(1)*sm(reach,0,dd[:,0])[:,None]
    return V
def on_collar(V,T,photo_):
    """lay the tank on the skin the page will draw, with the gap it had"""
    global V0,N0,tree
    keep=V0,N0,tree;V0=fit_neck(V0,photo_);N0=lap(normals(V0,T0),T0,4,.5);N0/=np.linalg.norm(N0,axis=1,keepdims=True)+1e-9;tree=cKDTree(V0);d=np.c_[V[:,0],0*V[:,0],V[:,2]-.015];u=V-d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9)*.005;D=(fit_neck(u,photo_)-u)*[0,1,1]   # keep the cut as seen from the front; only follow the skin in depth
    X=V+lap(D,T,12,.5);k=sm(1.38,1.43,V[:,1])
    for _ in range(4):X=cling(X,.0032,k);X=push(X,.0028);X=even(X,T,6);X=X*(1-k[:,None])+lap(X,T,2,.4)*k[:,None]
    X=cling(X,.0034,k);X=push(X,.0026);X=fair(X,T);X=push(X,.0020);X=fair(X,T,.006);V0,N0,tree=keep;return X
def finish(V,T,W,ls):
    """turn the edges ls under; returns the mesh and, for each added vertex, the edge vertex it came from"""
    VV=[V];TT_=[T];src=[np.arange(len(V))];o=len(V)
    for l in ls:
        R_,t_=rim(V,T,l);m=len(l);t_=np.where(t_>=len(V),t_-len(V)+o,t_);VV+=R_;TT_.append(t_);src.append(np.tile(l,3));o+=3*m
    s=np.concatenate(src);return np.concatenate(VV),np.concatenate(TT_),W[s],s
def four(V,W):
    """The page keeps four bones per vertex. Fade the fifth out here, or the shoulder edge steps where one bone replaces another"""
    c=np.sort(W,1)[:,-5]*sm(.24,.18,np.abs(V[:,0]))*sm(1.20,1.30,V[:,1]);W=np.maximum(W-c[:,None],0);return W/W.sum(1,keepdims=True)
def biggest(V,T,A):   # largest piece only
    from scipy.sparse import coo_matrix;from scipy.sparse.csgraph import connected_components
    n=len(V);_,l=connected_components(coo_matrix((np.ones(len(T)*2),(np.r_[T[:,0],T[:,1]],np.r_[T[:,1],T[:,2]])),(n,n)),False);k=np.bincount(l[T[:,0]]).argmax();return compact(V,T[l[T[:,0]]==k],A)
K_=CLOTH;MAT_={}
if _os.path.exists(_tp):MAT_=json.load(open(_tp)).get('material',{})
if 'man' in globals():man['outfit']={**MAT_,'tank_hem':K_['tank_hem']}   # app/claudia.js reads its cloth settings from here
# ---- tank
rx=K_['neck_rx']*front+(K_['neck_rx']+.006)*(1-front);ry=K_['neck_ry']*front+K_['neck_back_ry']*(1-front);yc=K_['neck_yc']
neckf=((np.abs(V0[:,0]/rx)**K_['neck_p']+np.abs((y-yc)/ry)**K_['neck_p'])**(1/K_['neck_p'])-1)*.07
acx=K_['arm_cx']*front+(K_['arm_cx']-.003)*(1-front);arx=K_['arm_rx']*front+(K_['arm_rx']+.007)*(1-front)
armf=((np.abs((ax-acx)/arx)**K_['arm_p']+np.abs((y-K_['arm_y'])/K_['arm_ry'])**K_['arm_p'])**(1/K_['arm_p'])-1)*.08
armw=W0[:,[ix['arm'+s] for s in'LR']+[ix['fore'+s] for s in'LR']+[ix['twist'+s] for s in'LR']+[ix['hand'+s] for s in'LR']].sum(1)
fing=W0[:,[i for i,n in enumerate(names) if n[0]=='f' and n[1:2].isdigit()]].sum(1)
torso=.55-armw-fing;hemT=K_['tank_hem']+.004*np.cos(np.clip(zz/.12,-1,1)*np.pi/2)
f=np.minimum.reduce([neckf,armf,y-hemT,torso*.2,np.where(y>1.38,armf,1),np.where(y<1.51,1,-1)])
TV,TT,TW=biggest(*clip(V0,T0,W0,f))
TV=even(TV,TT);TV=lap(TV,TT,14,.5);TV=push(TV,.0045);TV=lap(TV,TT,3,.4)
TV,TT,TW=finer(TV,TT,TW,2);TV=even(TV,TT,60)
for _ in range(3):TV=cling(TV,.0030,sm(1.37,1.43,TV[:,1]));TV=lap(TV,TT,2,.4)
# the knit hangs from the bust: it stands off the ribs a little toward the hem
drop=sm(K_['tank_hem']+.09,K_['tank_hem'],TV[:,1]);TV=push(TV,.0030+K_['tank_ease']*drop);tn=normals(TV,TT)
drape=.0011*np.sin(TV[:,1]*105+2.0*np.sin(TV[:,0]*17+.6)+TV[:,2]*22)*sm(1.29,1.24,TV[:,1])*sm(K_['tank_hem']+.012,K_['tank_hem']+.045,TV[:,1])
TV=TV+tn*drape[:,None];TV=lap(TV,TT,1,.4)
TQ=TV if 'CLOTH_SET' in globals() else on_collar(TV,TT,False);TV=on_collar(TV,TT,True)
ls=[l for l in loops(TT) if len(l)>30];hl=[l for l in ls if np.ptp(TV[l][:,1])<.03 and TV[l][:,1].mean()<1.3];el=[l for l in ls if l not in hl]
_al=[along(TV,l) for l in el];_ai=np.argmin([a[0] for a in _al],0);de=np.min([a[0] for a in _al],0)/K_['bind_w'];ds=np.array([a[1] for a in _al])[_ai,np.arange(len(TV))]
# ribs: columns of the knit. Upright on the front and back, wrapped round the sides
hx=np.interp(np.clip(TV[:,1],1.17,1.30),[1.17,1.22,1.26,1.30],[.112,.118,.126,.138]);zc_=.045;t_=np.arctan2(TV[:,0]/hx,(TV[:,2]-zc_)/.088)
a_=np.linspace(-np.pi,np.pi,721);sx=.125*np.sin(a_);szz=.088*np.cos(a_);arc=np.r_[0,np.cumsum(np.hypot(np.diff(sx),np.diff(szz)))];arc-=arc[360]
flatf=sm(1.33,1.40,TV[:,1]);un=np.interp(t_,a_,arc);side=np.where(TV[:,2]>.02,1,-1);ux=np.where(side>0,TV[:,0]*1.04,np.sign(TV[:,0])*arc[-1]-TV[:,0]*1.04)
ribu=un*(1-flatf)+ux*flatf
Vq,_,_,_=finish(TQ,TT,TW,ls);V_,T_t,W_,s_=finish(TV,TT,TW,ls);dd=de[s_];dd[len(TV):]=np.where(np.isin(s_[len(TV):],np.concatenate(el)),0,dd[len(TV):])
mesh('top',V_,T_t,four(V_,W_),uv=np.c_[ribu[s_],ds[s_]],extra={'bind':np.minimum(dd,4),'plain':Vq})   # plain: where it lies without the photo face
# ---- shorts
wl_=K_['waist_side']-K_['waist_dip']*np.clip(1-(V0[:,0]/.125)**2,0,1)*sm(-.02,.09,zz)
lh=K_['leg_in']+K_['leg_rise']*sm(.02,.18,ax)-.012*sm(.02,-.06,zz)
f=np.minimum.reduce([wl_-y,y-lh,np.where(armw+fing>.4,-1,1)*.01])
PV,PT,PW=biggest(*clip(V0,T0,W0,f))
PV=even(PV,PT,30);PV=lap(PV,PT,8,.5);PV=push(PV,.0035);PV,PT,PW=finer(PV,PT,PW,2);PV=even(PV,PT,10);PV=push(PV,.0030);PV=lap(PV,PT,3,.4);PV=push(PV,.0026)
pl=[l for l in loops(PT) if len(l)>30];dp=np.min([todist(PV,l) for l in pl],0)/.011
V_,T_p,W_,s_=finish(PV,PT,PW,pl);dd=dp[s_];dd[len(PV):]=0
mesh('pants',V_,T_p,W_,extra={'bind':np.minimum(dd,4)})
# ---- trousers: straight, ankle length, worn over the socks and ending above the shoe collar
TL,TLt,TLw=biggest(*clip(V0,T0,W0,np.minimum.reduce([wl_-y,y-K_['trouser_hem'],np.where(armw+fing>.4,-1,1)*.01])))
TL=even(TL,TLt,30);TL=lap(TL,TLt,8,.5);TL=push(TL,.0045);TL,TLt,TLw=finer(TL,TLt,TLw,2);TL=even(TL,TLt,10);TL=push(TL,.0045)
def straight(V):
    """open each leg out to a straight tube round its bones; the two legs never cross the middle"""
    V=V.copy()
    for s,sd in(('L',1),('R',-1)):
        m=V[:,0]*sd>0;q=V[m];p=np.array([J(n+s) for n in('foot','shin','thigh')]);c=np.c_[[np.interp(q[:,1],p[:,1],p[:,k]) for k in(0,2)]].T
        r=q[:,[0,2]]-c;d=np.linalg.norm(r,axis=1,keepdims=True);R_=np.interp(q[:,1],[.17,.30,.52,.70,.80,.86],[.074,.068,.068,.074,.070,0])[:,None]
        xz=c+r*np.maximum(d,R_)/np.maximum(d,1e-6);xz[:,0]=sd*np.maximum(xz[:,0]*sd,np.minimum(q[:,0]*sd,.004));q[:,[0,2]]=xz;V[m]=q
    return V
TL=straight(TL);TL=lap(TL,TLt,6,.5);TL=straight(TL);TL=lap(TL,TLt,2,.4)
crease=.0022*np.sin(TL[:,1]*130+3*nz3(TL,14))*(np.exp(-((TL[:,1]-.52)/.05)**2)+np.exp(-((TL[:,1]-.21)/.035)**2))+.0012*nz3(TL,22,4)*sm(.95,.80,TL[:,1])
TL=TL+normals(TL,TLt)*crease[:,None];TL=push(TL,.0030)
tl=[l for l in loops(TLt) if len(l)>30];dp=np.min([todist(TL,l) for l in tl],0)/.011
V_,T_p,W_,s_=finish(TL,TLt,TLw,tl);dd=dp[s_];dd[len(TL):]=0
mesh('trousers',V_,T_p,W_,extra={'bind':np.minimum(dd,4)})
# ---- base layer: a plain bra and briefs, so she is never bare when a garment comes off. The page shows each only without the garment over it
def under_layer(name,f):
    V,T,W=biggest(*clip(V0,T0,W0,f));V=even(V,T,30);V=lap(V,T,6,.5);V=push(V,.0030);V,T,W=finer(V,T,W,2);V=even(V,T,10);V=push(V,.0022);V=lap(V,T,2,.4);V=push(V,.0018)
    mesh(name,V,T,four(V,W))
braf=np.minimum.reduce([neckf-.004,armf-.004,y-1.215,torso*.2,np.where(y>1.38,armf-.004,1),np.where(y<1.51,1,-1)])
brf=np.minimum.reduce([1.030-.012*np.clip(1-(V0[:,0]/.125)**2,0,1)*sm(-.02,.09,zz)-y,y-(.868+.092*sm(.025,.16,ax)-.018*sm(.02,-.06,zz)),np.where(armw+fing>.4,-1,1)*.01])
under_layer('bra',braf);under_layer('briefs',brf)
# ---- skin: the whole body is kept. How far inside each garment a point lies is saved, and the page hides it only while that garment is worn
fb=cut+.016-y
foot=W0[:,[ix[a+s] for a in('shin','foot','toe') for s in'LR']].sum(1)
under=np.stack([np.minimum.reduce([armf-.016,neckf-.016,torso*.2,np.where(y<1.46,1,-1),y-hemT-.022]),   # tank
    np.minimum.reduce([wl_-.022-y,y-lh-.022,np.where(armw+fing>.4,-1,1)*.01]),                          # shorts
    np.minimum(K_['sock_top']-.02-y,foot-.5),                                                            # socks
    np.minimum(.110-y,foot-.5),                                                                          # shoes
    np.minimum.reduce([wl_-.022-y,y-K_['trouser_hem']-.022,np.where(armw+fing>.4,-1,1)*.01]),           # trousers
    braf-.006,brf-.006],1)
SV,ST,SA=clip(V0,T0,np.c_[W0,under],fb);SW,SU=SA[:,:NB],SA[:,NB:]
# ---- clavicle outline: the collarbone ridge, the hollow above it, the notch and the lower SCM, shaped on the skin only
# (the tank was already cut from the unchanged body, so the clothes stay as they were). scoring/tune_clavicle.py fits the sizes.
CLAV={'ridge':.0016,'hollow':.0012,'notch':.0018,'below':.0006,'scm':.0006,'yc':1.4405,'slope':-.06,'curve':.35,'wr':.0060,'on':1.}
_cp=_os.environ.get('CLAVICLE_JSON','../scoring/tuned_clavicle.json')
if _os.path.exists(_cp):CLAV.update(json.load(open(_cp)))
def clavicle(V,T,K):
    if not K.get('on',1.):return V
    N=normals(V,T);x,y,z=V.T;ax=np.abs(x);u=np.clip(ax-.016,0,None)
    yc=K['yc']+K['slope']*u+K['curve']*u*u          # ridge line: medial head beside the notch, easing out toward the shoulder
    front=sm(-.005,.035,z)*(1-sm(.112,.140,ax))
    span=sm(.010,.020,ax)
    dy=y-yc
    ridge=np.exp(-(dy/K['wr'])**2)
    hollow=np.exp(-((dy-K.get('hoff',.0125))/K.get('hw',.0080))**2)
    below=np.exp(-((dy+.0100)/.0065)**2)
    notch=np.exp(-(x/.0105)**2-((y-(K['yc']+.0045))/.0085)**2)
    # sternocleidomastoid: from the side of the neck down and in toward the notch
    t=np.clip((1.492-y)/.044,0,1);xs=.036-.024*t;ds=np.abs(ax-xs)
    scm=np.exp(-(ds/.0065)**2)*sm(1.446,1.456,y)*(1-sm(1.486,1.498,y))
    d=K['ridge']*ridge*span-K['hollow']*hollow*span-K['below']*below*span-K['notch']*notch+K['scm']*scm
    d=d*front*sm(1.404,1.417,y)*(1-sm(1.492,1.504,y))
    # keep the outline on the skin the tank leaves open, so the ridge cannot poke through the neckline
    fr=np.clip((z+.01)/.04,0,1)
    rxv=K_['neck_rx']*fr+(K_['neck_rx']+.006)*(1-fr);ryv=K_['neck_ry']*fr+K_['neck_back_ry']*(1-fr)
    nf=((np.abs(x/rxv)**K_['neck_p']+np.abs((y-K_['neck_yc'])/ryv)**K_['neck_p'])**(1/K_['neck_p'])-1)*.07
    exposed=sm(K.get('mask1',-.004),K.get('mask0',-.014),nf)
    d=np.where(d>0,d*exposed,d*np.maximum(exposed,K.get('under_in',0.)))
    return V+N*d[:,None]
SV=clavicle(SV,ST,CLAV)
mesh('body',SV,ST,four(SV,SW),extra={'under':SU[:,[0,1,5,6]],'legs':SU[:,[2,3,4]]})
# ---- socks and platform sneakers, two layers with one material. Tags: 0 upper, 1 sole, 2 laces, 3 sock
def sock(s):
    sd=1 if s=='L' else -1;f=np.minimum.reduce([K_['sock_top']-y,y-.075,V0[:,0]*sd-.02,.13-zz]);V,T,W=biggest(*clip(V0,T0,W0,f))
    V=even(V,T,20);V=lap(V,T,4,.5);V=push(V,.0035);V,T,W=finer(V,T,W,2);V=push(V,.0032);n=normals(V,T);an=J('foot'+s);th=np.arctan2(V[:,0]-an[0],V[:,2]-an[2]-.01);h=V[:,1]
    slouch=.0052*np.abs(np.sin(h*70+.9*np.sin(th+sd)+.6*np.sin(2*th)))**1.6*np.exp(-((h-.178)/.026)**2)+.0012*np.sin(h*120+1.2*np.sin(th*1+2))*sm(K_['sock_top']-.02,K_['sock_top']-.05,h)
    V=V+n*slouch[:,None];V=lap(V,T,1,.3);V=cling(V,.0020,sm(K_['sock_top']-.035,K_['sock_top']-.008,V[:,1]));l=[l for l in loops(T) if len(l)>20 and V[l][:,1].mean()>K_['sock_top']-.02]
    X,T,W,q=finish(V,T,W,l);return X,T,W,np.full(len(X),3.),np.c_[th[q]*.036,X[:,1]]
def shoe(s):
    sd=1 if s=='L' else -1;an=J('foot'+s)
    m=(W0[:,ix['foot'+s]]+W0[:,ix['toe'+s]]>.5)&(V0[:,1]<LIFT+.09);q=V0[m]
    di=np.array([sd*.10,0,1.]);di/=np.linalg.norm(di);si=np.array([di[2],0,-di[0]])
    c=np.array([q[:,0].mean(),0,0]);u=(q-c)@di;v=(q-c)@si;u0,u1=u.min()-.022,u.max()+.027
    k9=np.ones(9)/9;pad=lambda a:np.convolve(np.pad(a,4,'edge'),k9,'valid');S_=np.linspace(0,1,56);uu=u0+(u1-u0)*S_
    near=[abs(u-k)<.012 for k in uu];g_=lambda fn:np.array([fn(m_) if m_.sum()>5 else np.nan for m_ in near])
    lo=g_(lambda m_:np.percentile(v[m_],2));hi=g_(lambda m_:np.percentile(v[m_],98));tp=g_(lambda m_:q[m_,1].max())
    ok=~np.isnan(lo);lo,hi,tp=[pad(np.interp(uu,uu[ok],a[ok])) for a in(lo,hi,tp)]
    ell=lambda S:np.sqrt(np.clip(1-((S-.17)/.17).clip(-1,0)**2,0,1))*np.sqrt(np.clip(1-((S-.76)/.24).clip(0,1)**2.5,0,1))
    midf=lambda S:np.interp(S,S_,(lo+hi)/2);hwf=lambda S:np.maximum(np.interp(S,S_,(hi-lo)/2+.006),.036)
    soleT=lambda S:np.interp(S,[0,.12,.32,.50,.70,.88,1],[.086,.082,.070,.060,.055,.057,.062])
    soleB=lambda S:np.interp(S,[0,.05,.16,.34,.40,.52,.58,.80,.92,1],[.012,.004,0,0,.013,.013,.001,0,.004,.012])
    topd=pad(np.maximum(np.interp(S_,[0,.05,.16,.30,.40,.50,.60,.72,.84,.94,1],[.122,.130,.122,.114,.118,.112,.100,.088,.082,.076,.062]),np.where(S_>.42,tp+.007,0)))
    topf=lambda S:np.interp(S,S_,topd)
    at=lambda U,X,H:c+np.asarray(U)[...,None]*di+np.asarray(X)[...,None]*si+np.asarray(H)[...,None]*np.array([0,1.,0])
    V=[];T=[];tag=[];o=0
    def add(P,t_,tg,out=None):
        nonlocal o
        n=normals(P,t_);out=P-P.mean(0) if out is None else out
        if (out*n).sum()<0:t_=t_[:,::-1]
        V.append(P);T.append(t_+o);tag.append(np.full(len(P),float(tg)));o+=len(P)
    def quads(a,b,wrap=False):
        i,j=np.meshgrid(np.arange(a-1),np.arange(b if wrap else b-1),indexing='ij');return tris(np.stack([i*b+j,(i+1)*b+j,(i+1)*b+(j+1)%b,i*b+(j+1)%b],-1).reshape(-1,4))
    ex=.74
    def disp(S,A):   # stitched-on panels, as heights
        up=np.sin(A);edge=lambda d:sm(-.009,.009,d);k=0
        k=k+.0022*edge(.46+.13*np.sin(S*9+2.2)-up)                                    # mudguard round the bottom
        k=k+.0018*edge(S-(.80-.07*np.abs(np.cos(A))))                                 # toe cap
        k=k+.0022*edge(.24-.10*up-S)                                                  # heel counter
        lace=np.abs(A-np.pi/2);k=k+.0020*edge(.62-lace)*edge(lace-.33)*edge(S-.40)*edge(.70-S)   # eyelet stay
        d1=S-(.30+.26*up);k=k+.0018*edge(d1)*edge(.085-d1)*edge(.86-up)                # slanted side panel
        return k
    def surf(S,A,lift=0.):
        S,A=np.broadcast_arrays(np.asarray(S,float),np.asarray(A,float));ca=np.sign(np.cos(A))*np.abs(np.cos(A))**ex;sa=np.sin(A).clip(0,1)**.80;e=ell(S);b=soleT(S)-.014
        w=hwf(S)*np.maximum(e,.02)*(1-.34*sa*sm(.66,.36,S));k=disp(S,A)+lift;h=b+(topf(S)-b)*np.clip(e*1.35,0,1)**.55*sa
        return at(u0+(u1-u0)*S-(S-.5)*.002,midf(S)+(w+k*np.abs(np.cos(A)))*ca,h+k*sa)
    ns,na=110,81;Sg=.5-.5*np.cos(np.pi*np.linspace(.0,1,ns));Sg=.45*Sg+.55*np.linspace(0,1,ns);P=surf(Sg[:,None],np.linspace(0,np.pi,na)[None]).reshape(-1,3);add(P,quads(ns,na),0)
    # sole: one closed outline, stepped waves up the side, lugs and an arch below
    m1=72;Sa=.5-.5*np.cos(np.pi*np.linspace(0,1,m1));So=np.r_[Sa,Sa[::-1][1:-1]];sgn=np.r_[np.ones(m1),-np.ones(m1-2)];X0=midf(So)+sgn*hwf(So)*ell(So);U0=u0+(u1-u0)*So
    p2=np.c_[U0,X0];tg_=np.roll(p2,-1,0)-np.roll(p2,1,0);nr=np.c_[tg_[:,1],-tg_[:,0]];nr/=np.linalg.norm(nr,axis=1,keepdims=True)+1e-9
    if (nr*(p2-p2.mean(0))).sum()<0:nr=-nr
    b_=soleB(So);t0=soleT(So)+.0;lug=1-(1-sm(-.15,.25,np.sin((U0-u0)*2*np.pi/.031)))*sm(.97,.90,So)*sm(.03,.10,So);rows=[]
    P2=lambda k:np.c_[(U0-U0.mean())*k+U0.mean(),midf(So)+(X0-midf(So))*k]
    for k in(.03,.30,.55,.80,.93):p_=P2(k);rows.append(at(p_[:,0],p_[:,1],soleB((p_[:,0]-u0)/(u1-u0))+.003))
    nq=40
    for q_ in np.linspace(0,1,nq):
        wave=q_*4.2+.55*np.sin(So*8.5+.4)+.10*np.sin(So*19);g=.0095+.0035*np.sin(np.pi*min(q_*1.15,1))-.0100*sm(.90,1.,q_)-.004*sm(.10,0,q_)+.0030*(np.abs(np.sin(np.pi*wave))**.35-.7)*sm(.10,.25,q_)*sm(1.,.9,q_)
        g=g-.0035*(1-lug)*sm(.17,.12,q_);h=b_+(t0-b_)*q_+.0045*(1-lug)*sm(.20,.0,q_);p_=p2+nr*np.asarray(g)[:,None];rows.append(at(p_[:,0],p_[:,1],h))
    P=np.concatenate(rows);add(P,quads(nq+5,len(So),True),1)
    def cord(Q,r,k=6,tg=2,flat=1.):
        d=np.gradient(Q,axis=0);d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-9;n=np.cross(d,[.13,.2,.97]);n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9;b=np.cross(d,n);a=np.arange(k)*2*np.pi/k;rr=np.full(len(Q),r);rr[[0,-1]]*=.35
        P=(Q[:,None]+rr[:,None,None]*(np.cos(a)[None,:,None]*n[:,None]+flat*np.sin(a)[None,:,None]*b[:,None]));add(P.reshape(-1,3),quads(len(Q),k,True),tg,(P-Q[:,None]).reshape(-1,3))
    # padded collar: a cuff rising out of the upper, high at the heel tab, low under the ankle bones, folded over at the top
    uc=(an-c)@di+.012;vc=(an-c)@si;fi=np.linspace(0,2*np.pi,65)[:-1];rise=.012*np.clip(-np.cos(fi),0,1)**2+.008*np.clip(np.cos(fi),0,1)**2;R=[]
    for g_,h_ in((.008,-.056),(.0125,-.038),(.0155,-.022),(.0155,-.012),(.0160,-.009),(.0185,-.004),(.0180,.004),(.0140,.0095),(.0085,.0105),(.0035,.007),(.0010,-.002),(.000,-.018)):
        L=at(uc+(.046+g_)*np.cos(fi),vc+(.029+g_*.95)*np.sin(fi),.132+h_+rise*sm(-.05,-.01,h_));R.append(L)
    add(np.concatenate(R),quads(len(R),64,True),0,np.concatenate([L-at(uc,vc,.10) for L in R]))
    # tongue: a soft slab standing out of the laces
    a2,b2=np.meshgrid(np.linspace(0,1,14),np.linspace(0,2*np.pi,25)[:-1],indexing='ij');wd=.026*np.sqrt(np.clip(1-np.clip((a2-.72)/.28,0,1)**2.2,.02,1));P=at(uc+.066-.013*a2+.0048*np.sin(b2)+.004*np.sin(a2*np.pi),vc+wd*np.cos(b2),.100+.060*a2);add(P.reshape(-1,3),quads(14,24,True),0)
    # laces: crossed pairs, a bow and two loose ends
    ks=np.linspace(.66,.43,6);w_=np.linspace(0,1,15)
    for i in range(5):
        for d in(1,-1):cord(surf(ks[i]+(ks[i+1]-ks[i])*w_,np.pi/2+d*(.46-.92*w_),.0030+.0016*np.sin(w_*np.pi)),.0023,flat=.75)
    for k in(ks[0],):cord(surf(k,np.pi/2+.46-.92*w_,.003),.0023)
    kn=surf(.425,np.pi/2,.006);bz=lambda *p:sum(np.array(q_)*b_[:,None] for q_,b_ in zip(p,[(1-w2)**3,3*w2*(1-w2)**2,3*w2**2*(1-w2),w2**3]));w2=np.linspace(0,1,22);up_=np.array([0,1.,0])
    for d in(1,-1):
        cord(bz(kn,kn+si*d*.050+up_*.022+di*.004,kn+si*d*.058-up_*.028+di*.020,kn+di*.003),.0023)
        cord(bz(kn,kn+si*d*.018+up_*.012+di*.016,kn+si*d*.034+di*.022-up_*.004,kn+si*d*.043-up_*.040+di*.022),.0022)
    cord(np.array([kn-si*.007,kn+up_*.002,kn+si*.007]),.0045)
    V=np.concatenate(V);T=np.concatenate(T);W=np.zeros((len(V),NB));k=sm(u0+(u1-u0)*.60,u0+(u1-u0)*.76,(V-c)@di);W[:,ix['toe'+s]]=k;W[:,ix['foot'+s]]=1-k
    return V,T,W,np.concatenate(tag),np.c_[(V-c)@di,V[:,1]]
from scipy.spatial import ConvexHull
def footsock(s):
    """the whole foot, worn when the sneakers are off: inside them sock() stops at the instep"""
    sd=1 if s=='L' else -1;q=V0[(W0[:,ix['foot'+s]]+W0[:,ix['toe'+s]]>.5)&(V0[:,0]*sd>0)];tip=q[:,2].max();z0=tip-.068
    V,T,W=biggest(*clip(V0,T0,W0,np.minimum.reduce([K_['sock_top']-y,V0[:,0]*sd-.02,z0-zz])))
    # one rounded toe box over her separate toes: rings from the cut to the tip, each on the convex hull of the forefoot
    q=q[q[:,2]>z0-.012];H=q[ConvexHull(q).vertices];a,b=np.triu_indices(len(H),1)
    def ring(z):
        A,B=H[a],H[b];m=(A[:,2]-z)*(B[:,2]-z)<=0;A,B=A[m],B[m];k=((z-A[:,2])/(B[:,2]-A[:,2]+1e-12))[:,None];P=(A+(B-A)*k)[:,:2];h=ConvexHull(P);return P[h.vertices],h.equations
    l=max(loops(T),key=lambda l:V[l][:,2].mean());l=np.array(l);P0,_=ring(z0);c0=P0.mean(0);th=np.arctan2(*(V[l][:,:2]-c0).T[::-1]);m=len(l)
    rows=[l];N=14;VV=[V];WW=[W];o=len(V)
    for i in range(1,N):
        u=np.sin(i/N*np.pi/2);z=z0+(tip-z0-.001)*u;P,E=ring(z);c=P.mean(0);d=np.c_[np.cos(th),np.sin(th)];r=d@E[:,:2].T
        t=np.where(r>1e-9,-(E[:,:2]@c+E[:,2])/np.maximum(r,1e-9),np.inf).min(1);X=np.c_[c+d*t[:,None],np.full(m,z)]
        X=V[l]+(X-V[l])*sm(0,.35,u) if u<.35 else X
        VV.append(X);rows.append(np.arange(o,o+m));o+=m
    VV.append(np.r_[ring(tip-.001)[0].mean(0),tip][None]);rows.append(np.full(m,o))
    V=np.concatenate(VV);W=np.concatenate([W]+[W0[nearest(x)[0][:,0]] for x in VV[1:]])
    F=np.concatenate([np.stack([p_,r_,np.roll(r_,-1),np.roll(p_,-1)],1) for p_,r_ in zip(rows[:-1],rows[1:])]);Tc=tris(F);Tc=Tc[(Tc[:,0]!=Tc[:,1])&(Tc[:,1]!=Tc[:,2])&(Tc[:,0]!=Tc[:,2])]
    # wind the cap like the foot: a shared edge runs opposite ways in neighbouring triangles
    e=set(map(tuple,np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]])))
    if any((i,j) in e for t_ in Tc for i,j in((t_[0],t_[1]),(t_[1],t_[2]),(t_[2],t_[0]))):Tc=Tc[:,::-1]
    T=np.concatenate([T,Tc]);V=lap(V,T,3,.5)
    V=even(V,T,20);V=push(V,.0035);V=lap(V,T,3,.5);V=push(V,.0030)
    V[:,1]=np.maximum(V[:,1],LIFT)   # her sole stays on the floor
    n=normals(V,T);an=J('foot'+s);th=np.arctan2(V[:,0]-an[0],V[:,2]-an[2]-.01);h=V[:,1]
    slouch=.0052*np.abs(np.sin(h*70+.9*np.sin(th+sd)+.6*np.sin(2*th)))**1.6*np.exp(-((h-.178)/.026)**2)+.0012*np.sin(h*120+1.2*np.sin(th*1+2))*sm(K_['sock_top']-.02,K_['sock_top']-.05,h)
    V=V+n*slouch[:,None];V=cling(V,.0020,sm(K_['sock_top']-.035,K_['sock_top']-.008,V[:,1]));l=[l for l in loops(T) if len(l)>20 and V[l][:,1].mean()>K_['sock_top']-.02]
    X,T,W,q=finish(V,T,W,l);return X,T,W,np.full(len(X),3.),np.c_[th[q]*.036,X[:,1]]
for name_,make in(('shoes',shoe),('socks',sock),('footsocks',footsock)):
    _p=[make('L'),make('R')];_o=np.cumsum([0]+[len(a[0]) for a in _p])
    mesh(name_,np.concatenate([a[0] for a in _p]),np.concatenate([a[1]+k for a,k in zip(_p,_o)]),np.concatenate([a[2] for a in _p]),uv=np.concatenate([a[4] for a in _p]),extra={'bind':np.concatenate([a[3] for a in _p])})
# ---- coat: a smooth shell, open at the front; the skirt below the waist is cloth
hem=1.0
openx=.050+.018*sm(1.35,1.0,y)
neckc=(np.hypot(V0[:,0]/.083,(zz-.012)/.080)-1)*.08+np.maximum(1.46-y,0)*2
wrist=np.minimum((V0-J('handL')*[1,1,1])@((J('foreL')-J('handL'))/np.linalg.norm(J('foreL')-J('handL'))),9)
wl=lambda s:(V0-J('hand'+s))@((J('fore'+s)-J('hand'+s))/np.linalg.norm(J('fore'+s)-J('hand'+s)))-.012
wr=np.where(V0[:,0]>0,wl('L'),wl('R'));wr=np.where(ax>.2,wr,1)
fo=np.where((zz>.03)&(ax<.12),ax-openx,.05)
f=np.minimum.reduce([neckc,y-np.where(ax>.2,0,hem),wr,fo,np.where(y>1.53,-1,1.)])
f=np.where((ax<.2)&(y<hem),-1,f)
CV,CT,CW=biggest(*clip(V0,T0,W0,f))
yy=CV[:,1];aw=CW[:,[ix[a+s] for a in('arm','fore','twist','hand') for s in'LR']].sum(1)
fx=None
CV=lap(CV,CT,34,.5);fr_=sm(.0,.06,CV[:,2])*sm(1.42,1.34,yy)*(1-aw);gap=.0075+.003*aw+.009*sm(1.12,1.04,yy)+.007*fr_;CV=push(CV,gap);CV=lap(CV,CT,26,.5);CV=push(CV,gap*.7);CV=lap(CV,CT,3,.4)
# tailored sleeves: round about the arm's bones, not an offset of its muscles; wider than the arm, narrowing to the cuff
for s_ in 'LR':
    P_=[J('arm'+s_),J('fore'+s_),J('hand'+s_)];sd=np.where(CV[:,0]*J('arm'+s_)[0]>0)[0];best=np.full(len(sd),9.);ax_=np.zeros((len(sd),3));t_=np.zeros(len(sd));l0=0
    for a_,b_ in zip(P_[:-1],P_[1:]):
        d_=b_-a_;L=np.linalg.norm(d_);k=np.clip((CV[sd]-a_)@d_/L**2,0,1);q=a_+d_*k[:,None];dist=np.linalg.norm(CV[sd]-q,axis=1);m_=dist<best
        best[m_]=dist[m_];ax_[m_]=q[m_];t_[m_]=l0+k[m_]*L;l0+=L
    u=t_/l0;R_=np.interp(u,[0,.18,.45,.52,.75,1],[.060,.055,.047,.047,.043,.037])
    k=sm(.04,.22,u)*sm(.25,.75,aw[sd]);v=CV[sd]-ax_;CV[sd]=ax_+v*(1+k*(R_/np.maximum(best,1e-4)-1))[:,None]
CV=push(CV,.006+.003*aw);CV=lap(CV,CT,8,.5);CV=push(CV,.006);CV=even(CV,CT,24)
cn_=normals(CV,CT)
# sleeve creases gather at the elbow
el=np.minimum(np.linalg.norm(CV-J('foreL'),axis=1),np.linalg.norm(CV-J('foreR'),axis=1));dirn=(J('handL')-J('armL'))/np.linalg.norm(J('handL')-J('armL'))
s_=np.where(CV[:,0]>0,CV@dirn,(CV*[-1,1,1])@dirn)
soft=lambda v:np.sin(v*2*np.pi)
# a few shallow, rounded breaks: inside the elbow and at the waist
fold=.0022*soft(s_*13+.5*nz3(CV,9)+.3*np.arctan2(CV[:,2]-.02,CV[:,1]))*np.exp(-(el/.055)**2)*sm(.2,.9,aw)
fold+=.0016*soft(yy*11+CV[:,0]*np.sign(CV[:,0])*6+.6*nz3(CV,7,3))*np.exp(-((yy-1.10)/.05)**2)*(1-aw)*sm(.05,.11,np.abs(CV[:,0]))
CV+=cn_*fold[:,None];CV=lap(CV,CT,2,.4)
# round the waist the coat lies over her shorts: keep the folds outside them, and bend it with the same bones
k_=(sm(1.20,1.14,CV[:,1])*(1-aw))[:,None];ii,w=nearest(CV);CV=CV+(push(CV,.0065)-CV)*k_;CW=CW*(1-k_)+(W0[ii]*w[...,None]).sum(1)*k_
# that push goes by an averaged surface: below 1.14 hold 6.5 mm to the body's real one
tb=V0[T0];tb=tb[(tb[:,:,1].max(1)>.95)&(tb[:,:,1].min(1)<1.18)];bc=np.array([(i,j,12-i-j) for i in range(13) for j in range(13-i)])/12
skin=np.einsum('sk,tkx->tsx',bc,tb).reshape(-1,3);st_=cKDTree(skin);low=np.where((CV[:,1]<1.14)&(aw<.01))[0]
for _ in range(6):
    d,i=st_.query(CV[low]);CV[low]+=(CV[low]-skin[i])*(np.maximum(.00665-d,0)/np.maximum(d,1e-6))[:,None]
cn_=normals(CV,CT)
L_=[l for l in loops(CT) if len(l)>30];L_.sort(key=len,reverse=True)
main=L_[0];print('coat loops',[ (len(l),np.round(CV[l].mean(0),2).tolist()) for l in L_])
mp_=CV[main]
# split outer loop: hem run (low) and neck run (high)
low=mp_[:,1]<hem+.03;print('hem low',low.sum(),'breaks',(low&~np.roll(low,1)).sum(),np.round(mp_[~low][mp_[~low][:,1]<1.1],3)[:12].tolist())
k0=[i for i in range(len(main)) if low[i] and not low[i-1]]
def run(mask):
    n=len(main);best=[]
    for s0 in range(n):
        if mask[s0] and not mask[s0-1]:
            r_=[];i=s0
            while mask[i%n] and len(r_)<n:r_.append(main[i%n]);i+=1
            if len(r_)>len(best):best=r_
    return best
hr=run(low);nr_=run((mp_[:,1]>1.408)&((mp_[:,2]<.12)))
def resamp(P,n):
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];t_=np.linspace(0,s[-1],n);return np.stack([np.interp(t_,s,P[:,k]) for k in range(P.shape[1])],1)
VV=[CV];TTs=[CT];WWs=[CW];bd=[np.zeros(len(CV))];o=len(CV)
# collar
X=resamp(np.c_[CV[nr_],CW[nr_]],72);p=X[:,:3];w_=X[:,3:]
from scipy.ndimage import gaussian_filter1d
q_=gaussian_filter1d(p,3.5,axis=0,mode='nearest');q_[[0,-1]]=p[[0,-1]];p=q_;w_=gaussian_filter1d(w_,3.5,axis=0,mode='nearest')
ctr=np.array([0,0,.012]);rad=p-ctr;rad[:,1]=0;rad/=np.linalg.norm(rad,axis=1,keepdims=True)
tt=np.linspace(-1,1,72);H_=.040*(1-.45*tt**4)
shut_=(1-.9*np.abs(tt)**14)[:,None]   # the two ends are sewn closed
rows=[p+rad*g*shut_+np.array([0,1,0])*H_[:,None]*(h*shut_+.1*(1-shut_)) for g,h in((-.001,-.20),(-.001,.15),(.000,.50),(.003,.80),(.007,.98),(.010,1.0),(.0115,.90),(.0115,.62),(.0105,.30),(.0095,.0),(.0080,-.30))]
q=np.concatenate(rows);m=72;i,j=np.meshgrid(np.arange(m-1),np.arange(len(rows)-1),indexing='ij');t_=tris(np.stack([j*m+i,j*m+i+1,(j+1)*m+i+1,(j+1)*m+i],-1).reshape(-1,4))
if (normals(q,t_)[6*m:9*m]*np.tile(rad,(3,1))).sum()<0:t_=t_[:,::-1]
VV.append(q);TTs.append(t_+o);WWs.append(np.tile(w_,(len(rows),1)));bd.append(np.ones(len(q)));o+=len(q)
for l in L_[1:]:
    v,t_,w2=tube(CV[l],.0055,8,.7,cn_[l],CW[l]);VV.append(v);TTs.append(t_+o);WWs.append(w2);bd.append(np.ones(len(v)));o+=len(v)
# lapels: folded back from the front edge, laid on the chest
cn_=normals(CV,CT);fr=np.where((CV[:,2]>.0)&(aw<.4)&(CV[:,1]>1.05))[0];t2=cKDTree(CV[fr][:,:2])
def lay(x_,y_,k=6):
    d_,i_=t2.query(np.c_[x_,y_],k=k);w=np.exp(-(d_/.006)**2)+1e-7;w/=w.sum(1,keepdims=True);i_=fr[i_];n=(cn_[i_]*w[...,None]).sum(1);n/=np.linalg.norm(n,axis=1,keepdims=True)
    return (CV[i_][...,2]*w).sum(1),n,(CW[i_]*w[...,None]).sum(1)
ed=np.array([main[i] for i in range(len(main)) if 1.03<mp_[i,1]<1.44 and mp_[i,2]>.02]);nr2=48;nc2=12;LAPEL=[]
for sd_ in(1,-1):
    e_=ed[CV[ed,0]*sd_>0];e_=e_[np.argsort(CV[e_,1])];Yv=np.linspace(1.125,1.418,nr2);Xe=np.interp(Yv,CV[e_,1],CV[e_,0]*sd_)
    wd=np.interp(Yv,[1.125,1.16,1.22,1.30,1.350,1.3535,1.362,1.3655,1.418],[.002,.014,.036,.058,.065,.056,.054,.058,.047])
    U_=np.linspace(0,1,nc2);XX=Xe[:,None]+wd[:,None]*U_[None]-.0015;YY=np.broadcast_to(Yv[:,None]+(U_*wd[:,None])*.10,XX.shape)
    zz_,n_,w_=lay((XX*sd_).ravel(),YY.ravel());off_=(.0055*(1-U_)**.5*1.0+.0040+.0012*np.sin(U_*np.pi))[None].repeat(nr2,0);off_[:,-1]=.0012;off_[:,0]=-.002
    q=np.c_[(XX*sd_).ravel(),YY.ravel(),zz_]+n_*off_.reshape(-1,1)
    i,j=np.meshgrid(np.arange(nr2-1),np.arange(nc2-1),indexing='ij');t_=tris(np.stack([i*nc2+j,(i+1)*nc2+j,(i+1)*nc2+j+1,i*nc2+j+1],-1).reshape(-1,4))
    if (normals(q,t_)*n_).sum()<0:t_=t_[:,::-1]
    LAPEL.append(q.reshape(nr2,nc2,3)[:,-1]);tag_=np.full(XX.shape,2.);tag_[:,-2:]=2.6;VV.append(q);TTs.append(t_+o);WWs.append(w_);bd.append(tag_.ravel());o+=len(q)
# two horn buttons below the break
for yb in(1.095,1.035):
    e_=ed[CV[ed,0]>0];e_=e_[np.argsort(CV[e_,1])];x_=np.interp(yb,CV[e_,1],CV[e_,0])+.016;zb_,n_,w_=lay(np.array([x_]),np.array([max(yb,1.051)]));n_=n_[0]
    a_=np.linspace(0,2*np.pi,25)[:-1];tu=np.cross([0,1,0],n_);tu/=np.linalg.norm(tu);tv=np.cross(n_,tu);rr_=[(.0,.0030),(.006,.0030),(.0075,.0046),(.0098,.0042),(.0105,.002),(.0105,-.001)]
    q=np.concatenate([np.array([x_,yb,zb_[0]])+n_*h_+(np.cos(a_)[:,None]*tu+np.sin(a_)[:,None]*tv)*r_ for r_,h_ in rr_]);i,j=np.meshgrid(np.arange(24),np.arange(len(rr_)-1),indexing='ij');t_=tris(np.stack([j*24+i,(j+1)*24+i,(j+1)*24+(i+1)%24,j*24+(i+1)%24],-1).reshape(-1,4))
    if (normals(q,t_)@n_).sum()<0:t_=t_[:,::-1]
    VV.append(q);TTs.append(t_+o);WWs.append(np.repeat(w_,len(q),0));bd.append(np.full(len(q),4.));o+=len(q)
mesh('coat',np.concatenate(VV),np.concatenate(TTs),np.concatenate(WWs),extra={'bind':np.concatenate(bd)})
# ---- jacket: cropped to the waist, open at the front, a ribbed band on every edge. Worn instead of the coat
jx=.045+.022*sm(1.42,K_['jacket_hem'],y)
f=np.minimum.reduce([neckc,y-np.where(ax>.2,0,K_['jacket_hem']),wr,np.where((zz>.03)&(ax<.12),ax-jx,.05),np.where(y>1.53,-1,1.)])
f=np.where((ax<.2)&(y<K_['jacket_hem']),-1,f)
JV,JT,JW=biggest(*clip(V0,T0,W0,f))
ja=JW[:,[ix[a+s] for a in('arm','fore','twist','hand') for s in'LR']].sum(1)
JV=lap(JV,JT,30,.5);gap=.0090+.0035*ja+.004*sm(1.22,1.15,JV[:,1]);JV=push(JV,gap);JV=lap(JV,JT,18,.5);JV=push(JV,gap*.85);JV=lap(JV,JT,3,.4)
jn=normals(JV,JT);elb=np.minimum(np.linalg.norm(JV-J('foreL'),axis=1),np.linalg.norm(JV-J('foreR'),axis=1))
JV=JV+jn*(.0030*np.sin(JV[:,1]*170+2.5*nz3(JV,11))*np.exp(-(elb/.06)**2)+.0012*nz3(JV,13,5))[:,None];JV=lap(JV,JT,1,.4);jn=normals(JV,JT)
VJ=[JV];TJ=[JT];WJ=[JW];bj=[np.zeros(len(JV))];o_=len(JV)
for l in loops(JT):
    if len(l)<=30:continue
    v,t_,w2=tube(JV[l],.0065,8,.7,jn[l],JW[l]);VJ.append(v);TJ.append(t_+o_);WJ.append(w2);bj.append(np.ones(len(v)));o_+=len(v)
mesh('jacket',np.concatenate(VJ),np.concatenate(TJ),np.concatenate(WJ),extra={'bind':np.concatenate(bj)})
# cloth anchors: top row of the simulated skirt
NC=57
X=resamp(np.c_[CV[hr],CW[hr]],NC);
if X[0,0]>X[-1,0]:X=X[::-1]
i4,w4=skin4(X[:,3:]);put('skirt.p',shape(X[:,:3],X[:,3:]),'float32');put('skirt.si',i4,'uint8');put('skirt.sw',w4,'uint8');man['skirt']={'cols':NC,'rows':17,'len':.50}
print('skirt from',X[0,:3],'to',X[-1,:3])
