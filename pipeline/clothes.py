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
# ---- tank
rx=.079*front+.088*(1-front);ry=.082*front+.075*(1-front);yc=1.505
neckf=(np.hypot(V0[:,0]/rx,(y-yc)/ry)-1)*.07
acx=.195*front+.19*(1-front);arx=.083*front+.092*(1-front)
armf=(np.hypot((ax-acx)/arx,(y-1.41)/.135)-1)*.08
armw=W0[:,[ix['arm'+s] for s in'LR']+[ix['fore'+s] for s in'LR']+[ix['twist'+s] for s in'LR']+[ix['hand'+s] for s in'LR']].sum(1)
fing=W0[:,[i for i,n in enumerate(names) if n[0]=='f' and n[1:2].isdigit()]].sum(1)
torso=.55-armw-fing
f=np.minimum.reduce([neckf,armf,y-.93,torso*.2,np.where(y>1.38,armf,1),np.where(y<1.51,1,-1)])
TV,TT,TW=clip(V0,T0,W0,f)
# largest piece only
def biggest(V,T,A):
    from scipy.sparse import coo_matrix;from scipy.sparse.csgraph import connected_components
    n=len(V);_,l=connected_components(coo_matrix((np.ones(len(T)*2),(np.r_[T[:,0],T[:,1]],np.r_[T[:,1],T[:,2]])),(n,n)),False);k=np.bincount(l[T[:,0]]).argmax();return compact(V,T[l[T[:,0]]==k],A)
TV,TT,TW=biggest(TV,TT,TW)
for l in loops(TT):   # even curves at the neck and armholes
    if len(l)>30:
        for _ in range(40):TV[l]=TV[l]*.5+(np.roll(TV[l],1,0)+np.roll(TV[l],-1,0))*.25
TV=lap(TV,TT,14,.5);TV=push(TV,.0045);TV=lap(TV,TT,3,.4);TV=push(TV,.0035)
tn=normals(TV,TT)
VV=[TV];TTs=[TT];WWs=[TW];bind=[np.zeros(len(TV))];o=len(TV)
for l in loops(TT):
    if len(l)<30:continue
    p=TV[l]
    # even spacing
    if p[:,1].mean()<1.0:continue
    v,t_,w_=tube(p,.0052,8,.42,tn[l],TW[l]);VV.append(v);TTs.append(t_+o);WWs.append(w_);bind.append(np.ones(len(v)));o+=len(v)
V_=np.concatenate(VV);mesh('top',V_,np.concatenate(TTs),np.concatenate(WWs),extra={'bind':np.concatenate(bind)})
# ---- trousers
waist=1.045
f=np.minimum.reduce([waist-y,y-(LIFT+.045),np.where(armw+fing>.4,-1,1)*.01])
PV,PT,PW=biggest(*clip(V0,T0,W0,f))
PV=lap(PV,PT,10,.5)
sg=np.sign(PV[:,0]);yy=PV[:,1]
hip,kn,an=J('thighL'),J('shinL'),J('footL')
cx=np.interp(yy,[an[1],kn[1],hip[1]],[an[0],kn[0],hip[0]]);cz=np.interp(yy,[an[1],kn[1],hip[1]],[an[2]+.012,kn[2]-.006,hip[2]-.008])
d=np.c_[np.abs(PV[:,0])-cx,PV[:,2]-cz];r=np.hypot(*d.T);th=np.arctan2(d[:,1],d[:,0])
Rt=np.interp(yy,[.06,.12,.3,.52,.7,.86],[.104,.102,.097,.092,.092,.094])
leg=1-sm(.80,.93,yy)
fold=.0045*np.sin(yy*95+2.2*np.sin(th+sg)+sg)*np.exp(-((yy-.13)/.085)**2)+.003*np.sin(yy*70+1.8*np.sin(th*1.0+1))*np.exp(-((yy-.5)/.07)**2)+.0022*np.sin(th*3+yy*9+sg*2)*leg
nr=np.maximum(r+.006,Rt+fold)
Q=PV.copy();Q[:,0]=sg*np.maximum(cx+d[:,0]/r*nr,.003);Q[:,2]=cz+d[:,1]/r*nr
hipE=push(PV,.007+.006*sm(waist,.93,yy))
PV2=hipE*(1-leg[:,None])+Q*leg[:,None]
PV2=lap(PV2,PT,4,.5);PV2[:,1]=np.where(yy<.13,PV2[:,1]-(.13-yy)*.35,PV2[:,1])
PV2=push(PV2,.004)
pn=normals(PV2,PT);VV=[PV2];TTs=[PT];WWs=[PW];o=len(PV2);bd=[np.zeros(o)]
for l in loops(PT):
    if len(l)<30:continue
    p=PV2[l];w_=PW[l]
    if p[:,1].mean()>.8:
        # waistband: a flat strip standing on the waist line
        q=np.concatenate([p+pn[l]*k+np.array([0,h,0]) for k,h in((.0005,-.034),(.0035,-.033),(.0035,.004),(.001,.006),(-.003,.004))]);m=len(l);i,j=np.meshgrid(np.arange(m),np.arange(4),indexing='ij')
        F_=np.stack([j*m+i,j*m+(i+1)%m,(j+1)*m+(i+1)%m,(j+1)*m+i],-1).reshape(-1,4)[:,::1];t_=tris(F_)
        if (normals(q,t_)[m:3*m]*np.tile(pn[l],(2,1))).sum()<0:t_=t_[:,::-1]
        VV.append(q);TTs.append(t_+o);WWs.append(np.tile(w_,(5,1)));bd.append(np.ones(len(q)));o+=len(q)
    else:
        v,t_,w2=tube(p,.0045,8,.6,pn[l],w_);VV.append(v);TTs.append(t_+o);WWs.append(w2);bd.append(np.ones(len(v)));o+=len(v)
mesh('pants',np.concatenate(VV),np.concatenate(TTs),np.concatenate(WWs),extra={'bind':np.concatenate(bd)})
# ---- visible skin only
fb=np.minimum.reduce([cut+.016-y,np.maximum(y-1.02,np.abs(V0[:,0])-.3)])
vis=~((f>.03)|((y<1.40)&(torso>.12)&(armf>.028)&(neckf>.028)))
hide=np.minimum.reduce([armf-.016,neckf-.016,torso*.2,y-0,np.where(y<1.46,1,-1)]) # deep under the tank
hide=np.where((torso>0)&(y<1.2),1,hide)
f=np.minimum(fb,-hide)
SV,ST,SW=clip(V0,T0,W0,f);SV0=SV
mesh('body',SV,ST,SW)
# ---- sneakers
def shoe(s):
    sd=1 if s=='L' else -1;an=J('foot'+s);toe=J('toe'+s)
    m=(W0[:,ix['foot'+s]]+W0[:,ix['toe'+s]]>.5)&(V0[:,1]<LIFT+.09);q=V0[m]
    di=np.array([toe[0]-an[0],0,toe[2]-an[2]]);di/=np.linalg.norm(di);di=np.array([sd*.10,0,1.]);di/=np.linalg.norm(di);si=np.array([di[2],0,-di[0]])
    c=np.array([q[:,0].mean(),0,0]);u=(q-c)@di;v=(q-c)@si
    u0,u1=u.min()-.012,u.max()+.02;ns=56;S_=np.linspace(0,1,ns);uu=u0+(u1-u0)*S_
    lo=np.array([np.percentile(v[abs(u-k)<.012],2) if (abs(u-k)<.012).sum()>5 else np.nan for k in uu]);hi=np.array([np.percentile(v[abs(u-k)<.012],98) if (abs(u-k)<.012).sum()>5 else np.nan for k in uu])
    ok=~np.isnan(lo);lo=np.interp(uu,uu[ok],lo[ok]);hi=np.interp(uu,uu[ok],hi[ok]);k=np.ones(9)/9
    pad=lambda a:np.convolve(np.pad(a,4,'edge'),k,'valid');lo,hi=pad(lo),pad(hi);mid=(lo+hi)/2;hw=(hi-lo)/2+.007
    cap=np.sqrt(np.clip(1-((S_-.16)/.16).clip(-1,0)**2,0,1))*np.sqrt(np.clip(1-((S_-.80)/.20).clip(0,1)**2.4,0,1));hw=np.maximum(hw,.036)*cap
    top=np.interp(S_,[0,.06,.2,.34,.5,.66,.82,.94,1],[.086,.098,.098,.092,.076,.060,.050,.040,.018]);top=pad(top)
    top*=np.clip(cap*1.5,0,1)**.5
    V=[];T=[];tag=[];o=0
    def grid(P,tg):
        nonlocal o
        a,b=P.shape[:2];i,j=np.meshgrid(np.arange(a-1),np.arange(b-1),indexing='ij');F_=np.stack([i*b+j,(i+1)*b+j,(i+1)*b+j+1,i*b+j+1],-1).reshape(-1,4);t_=tris(F_)
        n=normals(P.reshape(-1,3),t_);ce=P.reshape(-1,3).mean(0)
        if ((P.reshape(-1,3)-ce)*n).sum()<0:t_=t_[:,::-1]
        V.append(P.reshape(-1,3));T.append(t_+o);tag.append(np.full(a*b,tg));o+=a*b
    A=np.linspace(0,np.pi,33);e=.72
    ca=np.sign(np.cos(A))*np.abs(np.cos(A))**e;sa=np.sin(A)**.8
    wt=1-.36*sa[None]*sm(.62,.3,S_)[:,None]*1.0
    P=c+uu[:,None,None]*di+((mid[:,None]+hw[:,None]*ca[None]*wt)[...,None])*si;P=np.broadcast_to(P,(ns,33,3)).copy();P[...,1]=LIFT-.008+top[:,None]*sa[None]
    grid(P,0)
    # sole: closed outline, three stacked bulges
    out=np.concatenate([np.c_[uu,mid+hw],np.c_[uu,mid-hw][::-1]]);ctr=np.array([[uu.mean(),mid.mean()]]);nrm=out-np.c_[np.clip(out[:,0],uu[8],uu[-14]),np.interp(out[:,0],uu,mid)];nrm/=np.linalg.norm(nrm,axis=1,keepdims=True)+1e-9
    prof=[(-.03,0.0),(.004,.0),(.0095,.003),(.0105,.010),(.006,.014),(.0125,.017),(.0135,.026),(.0085,.031),(.0115,.034),(.010,.041),(.002,.044)]
    U=out[:,0];wv=.0035*np.sin((U-U.min())*75)
    rows=[]
    for g,h in prof:
        pt=out+nrm*(g if g>0 else 0)[...,None] if False else out+nrm*max(g,-.0)*(1+.0*wv[:,None]);
        if g<0:pt=np.c_[out[:,0]*.96+U.mean()*.04,np.interp(out[:,0],uu,mid)+(out[:,1]-np.interp(out[:,0],uu,mid))*.5]
        hh=h+(wv if .012<h<.032 else 0)+(sm(.86,1,(U-U.min())/np.ptp(U))*.010*(h<.012))+(.006*sm(.35,0,(U-U.min())/np.ptp(U))*(h>.03))
        rows.append(c+pt[:,:1]*di+pt[:,1:]*si+np.c_[0*U,0*U+hh,0*U])
    P=np.array(rows);a_,b_=P.shape[:2];i,j=np.meshgrid(np.arange(a_-1),np.arange(b_),indexing='ij');t_=tris(np.stack([i*b_+j,(i+1)*b_+j,(i+1)*b_+(j+1)%b_,i*b_+(j+1)%b_],-1).reshape(-1,4));q_=P.reshape(-1,3)
    if ((q_-q_.mean(0))*normals(q_,t_)).sum()<0:t_=t_[:,::-1]
    V.append(q_);T.append(t_+o);tag.append(np.full(len(q_),1));o+=len(q_)
    # laces
    for k in np.linspace(.40,.66,6):
        i=int(k*(ns-1));a=np.linspace(.30*np.pi,.70*np.pi,14);cc_=np.sign(np.cos(a))*np.abs(np.cos(a))**e;ss=np.sin(a)**.8
        L_=c+(uu[i]+.004*np.cos(a*2)[:,None]*0)*di+((mid[i]+hw[i]*cc_*(1-.36*ss*sm(.62,.3,S_[i])))[:,None])*si;L_[:,1]=LIFT-.008+top[i]*ss+.0022
        ring=np.linspace(0,2*np.pi,7);G_=L_[:,None]+.0034*np.cos(ring)[None,:,None]*di+np.array([0,.0024,0])*np.sin(ring)[None,:,None];grid(G_,2)
    V=np.concatenate(V);T=np.concatenate(T);W=np.zeros((len(V),NB));k=sm(u0+(u1-u0)*.60,u0+(u1-u0)*.76,(V-c)@di);W[:,ix['toe'+s]]=k;W[:,ix['foot'+s]]=1-k
    return V,T,W,np.concatenate(tag)
A_,B_=shoe('L'),shoe('R')
mesh('shoes',np.r_[A_[0],B_[0]],np.r_[A_[1],B_[1]+len(A_[0])],np.r_[A_[2],B_[2]],extra={'bind':np.r_[A_[3],B_[3]].astype(float)})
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
cn_=normals(CV,CT)
# sleeve creases gather at the elbow
el=np.minimum(np.linalg.norm(CV-J('foreL'),axis=1),np.linalg.norm(CV-J('foreR'),axis=1));dirn=(J('handL')-J('armL'))/np.linalg.norm(J('handL')-J('armL'))
s_=np.where(CV[:,0]>0,CV@dirn,(CV*[-1,1,1])@dirn)
# folds are sharp on top and slack between: ridges, not waves
rdg=lambda v:1-2*np.abs(v-np.floor(v)-.5)*2
fold=.0042*rdg(s_*15+.9*nz3(CV,11)+.35*np.arctan2(CV[:,2]-.02,CV[:,1]))*np.exp(-(el/.075)**2)+.0012*rdg(s_*6+2.6*nz3(CV,9,1)+.4*np.arctan2(CV[:,2]-.02,CV[:,1]))*sm(.2,.9,aw)
arm_=np.minimum(np.linalg.norm(CV-J('armL')*[1.05,.97,1],axis=1),np.linalg.norm(CV-J('armR')*[1.05,.97,1],axis=1))
fold+=.0030*rdg(CV[:,0]*16*np.sign(CV[:,0])+CV[:,1]*11+.6*nz3(CV,10,2))*np.exp(-(arm_/.07)**2)*(1-.6*aw)
fold+=.0030*rdg(yy*17+CV[:,0]*np.sign(CV[:,0])*9+1.0*nz3(CV,8,3))*np.exp(-((yy-1.10)/.055)**2)*(1-aw)*sm(.05,.11,np.abs(CV[:,0]))
dl=np.minimum(np.linalg.norm(CV-J('armL')*[1.22,.985,1],axis=1),np.linalg.norm(CV-J('armR')*[1.22,.985,1],axis=1))
fold=fold*1.4-.013*np.exp(-(dl/.066)**2)   # a set-in sleeve sits flat on the shoulder
CV+=cn_*(fold+.0010*nz3(CV,14,2))[:,None];CV=lap(CV,CT,1,.4)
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
ctr=np.array([0,0,.012]);rad=p-ctr;rad[:,1]=0;rad/=np.linalg.norm(rad,axis=1,keepdims=True)
tt=np.linspace(-1,1,72);H_=.036*(1-.30*np.abs(tt)**5)
shut_=(1-.9*np.abs(tt)**14)[:,None]   # the two ends are sewn closed
rows=[p+rad*g*shut_+np.array([0,1,0])*H_[:,None]*(h*shut_+.1*(1-shut_)) for g,h in((-.001,-.25),(-.002,.0),(-.001,.5),(.001,.85),(.005,1.02),(.010,.98),(.015,.72),(.019,.36),(.0215,-.05),(.0185,-.42),(.0150,-.44))]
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
    wd=np.interp(Yv,[1.125,1.16,1.22,1.30,1.350,1.3535,1.362,1.3655,1.418],[.002,.014,.036,.060,.071,.052,.049,.060,.047])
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
# cloth anchors: top row of the simulated skirt
NC=57
X=resamp(np.c_[CV[hr],CW[hr]],NC);
if X[0,0]>X[-1,0]:X=X[::-1]
i4,w4=skin4(X[:,3:]);put('skirt.p',X[:,:3],'float32');put('skirt.si',i4,'uint8');put('skirt.sw',w4,'uint8');man['skirt']={'cols':NC,'rows':17,'len':.50}
print('skirt from',X[0,:3],'to',X[-1,:3])
