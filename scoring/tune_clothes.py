"""Fits Claudia's outfit to the reference sheet and scores it.

  .venv/bin/python scoring/tune_clothes.py fit                fit the cut to the photos, write scoring/tuned_clothes.json
  .venv/bin/python scoring/tune_clothes.py measure [out.json] score the outfit now in app/assets (draws it in Chrome first)
  .venv/bin/python scoring/tune_clothes.py picture <before> <after> <out.png>   photo beside render, from two measure folders

After a fit run ./build.sh. The four photos: the portrait (same camera as the render), and the front, three-quarter and back
full-body tiles. The body differs a little from the photo's, so those three are compared between shared landmarks."""
import sys,os,json,subprocess
import numpy as np,cv2
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));PIPE=ROOT+'/pipeline';JSON=ROOT+'/scoring/tuned_clothes.json';OUT=ROOT+'/scoring/renders/clothes'
sys.path.insert(0,PIPE)
K=2880/819;TILE={'front':(8,335,261,662),'angle':(454,349,628,659),'back':(633,349,807,659)}
MARK={'chin':340,'crotch':1089,'left':204,'right':678}          # front tile, pixels: chin, crotch, outer shoulders
CHIN,CROTCH=1.555,.878                                           # the same points on her, metres
TORSO_DX=-14                                                     # her shoulders sit this far left of her face in the portrait, pixels
SHANK={'sock_top':.48,'collar':.30,'shoe_length':.56}            # three-quarter tile, far leg, as parts of knee-to-floor
# ------------------------------------------------------------------ the photos
def photo(t):
    if t=='bust':return cv2.imread(PIPE+'/crop_front.png')
    S=cv2.imread(ROOT+'/reference/claudia-reference-sheet.png');x0,y0,x1,y1=[int(v*K) for v in TILE[t]];return S[y0:y1,x0:x1]
SEED={('front','top'):((.33,.33,.69,.67),[(.5,.5),(.42,.6),(.6,.6),(.4,.36),(.63,.36),(.65,.55),(.36,.6)]),('front','pants'):((.28,.68,.722,.97),[(.5,.85),(.35,.88),(.68,.88),(.4,.76),(.66,.76)]),
 ('angle','top'):((.29,.13,.55,.36),[(.4,.27),(.48,.29),(.45,.2),(.35,.3)]),('angle','pants'):((.26,.32,.55,.5),[(.4,.4),(.48,.44),(.33,.45)]),
 ('back','top'):((.4,.15,.69,.375),[(.55,.25),(.5,.33),(.62,.22),(.48,.3)]),('back','pants'):((.33,.375,.65,.56),[(.5,.45),(.42,.5),(.58,.5)]),('bust','top'):((.17,.69,.86,1),[(.3,.95),(.5,.95),(.7,.95),(.24,.8),(.75,.8)])}
def cut_out(t,g):
    """garment mask in a photo: grab-cut from brightness and a few sure points"""
    cv2.setRNGSeed(1);im=photo(t);h,w=im.shape[:2];r,pts=SEED[t,g];lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB);m=np.zeros((h,w),np.uint8);x0,y0,x1,y1=[int(a*b) for a,b in zip(r,(w,h,w,h))];m[y0:y1,x0:x1]=cv2.GC_PR_BGD
    pr=(lab[...,0]>150)&(lab[...,1]<134)&(lab[...,2]<134) if g=='top' else lab[...,0]<75
    m[pr&(m==cv2.GC_PR_BGD)]=cv2.GC_PR_FGD
    for x,y in pts:cv2.circle(m,(int(x*w),int(y*h)),12,1,-1)
    cv2.grabCut(im,m,None,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK);q=((m==1)|(m==3)).astype(np.uint8)
    q=cv2.morphologyEx(q,cv2.MORPH_OPEN,np.ones((13,13) if g=='pants' else (5,5)));_,l,s,_=cv2.connectedComponentsWithStats(q);q=(l==1+s[1:,4].argmax()).astype(np.uint8);return cv2.morphologyEx(q,cv2.MORPH_CLOSE,np.ones((9,9)))
_ref={}
def ref(t,g):
    if (t,g) not in _ref:_ref[t,g]=cut_out(t,g)
    return _ref[t,g]
# ------------------------------------------------------------------ her, posed as the page poses her
def pose(V,W,view):
    B=np.array(view['bones']).reshape(-1,4,4).transpose(0,2,1);M=np.einsum('nb,bij->nij',W/W.sum(1,keepdims=True),B);return np.einsum('nij,nj->ni',M,np.c_[V,np.ones(len(V))])[:,:3]
def fit_neck(V):
    """fitNeck in app/claudia.js, photo mode: the collar's shape on the page"""
    s=lambda a,b,v:(lambda t:t*t*(3-2*t))(np.clip((v-a)/(b-a),0,1));V=V.copy();x,y,z=V.T.copy();on=(y>=1.435)&(y<=1.565);z=np.where(on,z-.023*s(1.435,1.501,y)*s(1.565,1.539,y)*s(-.022,.055,z)*s(.104,.071,z)*s(.077,.032,np.abs(x)),z)
    c=.045-.048;o=V[:,2]-.015;d=np.hypot(x,o);b=np.where(on,s(1.445,1.504,y)*s(1.544,1.518,y)*s(.128,.074,d)*s(.097,.074,V[:,2]),0);k=(.048+np.maximum(0,1.504-y)*(.32+.68*s(.05,.092,d)))/np.maximum(d,.001)
    return np.c_[x+b*(x*k-x),y,z+b*(c+o*k-z)]
def screen(X,view):
    P=np.array(view['vp']).reshape(4,4).T;q=np.c_[X,np.ones(len(X))]@P.T;return np.c_[(q[:,0]/q[:,3]+1)*view['w']/2,(1-q[:,1]/q[:,3])*view['h']/2,q[:,3]]
_flat={};_keep=[]
def draw(parts,view,to,size):
    """nearest-last painting of the parts, cloth winning over the skin it lies on; to() maps screen pixels to the photo's pixels"""
    T=[];S=[];C=[];o=0
    for c,(V,t,W) in parts.items():
        key=(id(V),id(view));s=_flat.get(key) if c==1 else None
        if s is None:
            s=screen(pose(fit_neck(V) if c==1 else V,W,view),view)
            if c==1:_flat[key]=s;_keep.append((V,view))
        s=s.copy();s[:,:2]=to(s[:,:2]);S.append(s);T.append(t+o);C.append(np.full(len(t),c));o+=len(V)
    S=np.concatenate(S);T=np.concatenate(T);C=np.concatenate(C);tri=S[T];h,w=size;m=np.zeros((h,w),np.uint8)
    k=(tri[...,0].max(1)>0)&(tri[...,0].min(1)<w)&(tri[...,1].max(1)>0)&(tri[...,1].min(1)<h);tri=tri[k];C=C[k];i=np.argsort(-tri[...,2].mean(1)-np.where(C==1,.012,0));p=np.round(tri[...,:2]*16).astype(np.int32)
    for a in i:cv2.fillConvexPoly(m,p[a],int(C[a]),cv2.LINE_8,4)
    return m
def sheet_map(view):
    w,h=view['w'],view['h'];k=min(w/899,h/1123);return lambda s:(s-[(w-899*k)/2,(h-1123*k)/2])/k+[TORSO_DX,0]
_fm={}
def front_map(view,body):
    if id(body[0]) in _fm:return _fm[id(body[0])]
    X=pose(fit_neck(body[0]),body[2],view);s=screen(X,view);m=(X[:,1]>1.33)&(X[:,1]<1.42);l,r=s[m,0].min(),s[m,0].max();y=screen(np.array([[0,CHIN,.05],[0,CROTCH,.05]]),view)[:,1]
    f=_fm[id(body[0])]=lambda q:np.c_[MARK['left']+(q[:,0]-l)/(r-l)*(MARK['right']-MARK['left']),MARK['chin']+(q[:,1]-y[0])/(y[1]-y[0])*(MARK['crotch']-MARK['chin'])]
    return f
def edge_error(a,b,box):
    """mean distance between two outlines inside a box, pixels"""
    x0,y0,x1,y1=box;E=[]
    for u,v in((a,b),(b,a)):
        cu=cv2.morphologyEx(u,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8));cv=cv2.morphologyEx(v,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8));d=cv2.distanceTransform((cv==0).astype(np.uint8),cv2.DIST_L2,5);s=np.zeros_like(cu);s[y0:y1,x0:x1]=1;E.append(d[(cu>0)&(s>0)])
    return float(np.concatenate(E).mean())
iou=lambda a,b:float((a&b).sum()/max((a|b).sum(),1))
def cut_scores(M,views,quick=False):
    """M: body, top, pants as (V,T,W)"""
    v=views['bust'];b=(draw({1:M['body'],2:M['top']},v,sheet_map(v),(1123,899))==2).astype(np.uint8);R=ref('bust','top');b[:790]=0;R=R.copy();R[:790]=0;q={'portrait_iou':iou(b,R),'neck_strap_edge_px':edge_error(b,R,(130,790,770,1115))}
    v=views['front'];f=draw({c:M[k] for c,k in((1,'body'),(2,'top'),(3,'pants')) if k in M},v,front_map(v,M['body']),(1149,889));q['front_tank_iou']=iou((f==2).astype(np.uint8),ref('front','top'));
    if 'pants' in M:q['front_bottoms_iou']=iou((f==3).astype(np.uint8),ref('front','pants'))
    if quick:return q
    for t in('front','angle','back'):
        m=draw({1:M['body'],2:M['top'],3:M['pants']},views[t],lambda s:s,(views[t]['h'],views[t]['w']));A=lambda k:np.where(k.any(1))[0]
        def part(a,b_):
            a,b_=A(a),A(b_);l=b_[-1]-a[0];return (a[-1]-a[0])/l,(b_[-1]-b_[0])/l
        r,h=part(ref(t,'top')>0,ref(t,'pants')>0),part(m==2,m==3);q[t+'_tank_length']=[r[0],h[0]];q[t+'_bottoms_length']=[r[1],h[1]]
    return q
# ------------------------------------------------------------------ colour and knit, from the rendered portrait
def cloth_scores(img,view):
    R=photo('bust');k=min(view['w']/899,view['h']/1123);im=cv2.imread(img);x0,y0=(view['w']-899*k)/2,(view['h']-1123*k)/2;H=cv2.warpAffine(im,np.float32([[1/k,0,-x0/k],[0,1/k,-y0/k]]),(899,1123),flags=cv2.INTER_AREA)
    def one(im):
        p=im[1070:1118,370:580];g=cv2.cvtColor(p,cv2.COLOR_BGR2GRAY).astype(float);d=g-cv2.GaussianBlur(g,(0,0),8);sp=sum(np.abs(np.fft.rfft(d.mean(0)*np.hanning(d.shape[1]),4096))**2 for _ in (0,));f=np.fft.rfftfreq(4096);ok=(f>1/16)&(f<1/4);i=np.argmax(np.where(ok,sp,0))
        l=cv2.cvtColor(np.float32(p.reshape(-1,1,3)/255.),cv2.COLOR_BGR2LAB).reshape(-1,3).mean(0);return l,float(1/f[i]),float(d.mean(0).std())
    a,b=one(R),one(H);return {'tank_lab_photo':a[0].round(1).tolist(),'tank_lab':b[0].round(1).tolist(),'tank_delta_e':float(np.linalg.norm(a[0]-b[0])),'rib_pitch_px':[a[1],b[1]],'rib_contrast':[a[2],b[2]]}
def dark_scores(img,view,M):
    m=draw({1:M['body'],2:M['top'],3:M['pants']},view,lambda s:s,(view['h'],view['w']));L=lambda im,k:cv2.cvtColor(np.float32(im/255.),cv2.COLOR_BGR2LAB)[k].mean(0)
    r=L(photo('front'),ref('front','pants')>0);h=L(cv2.imread(img),cv2.erode((m==3).astype(np.uint8),np.ones((9,9)))>0);return {'bottoms_lab_photo':r.round(1).tolist(),'bottoms_lab':h.round(1).tolist(),'bottoms_delta_e':float(np.linalg.norm(r-h))}
# ------------------------------------------------------------------ sources of her meshes
def from_assets(app=ROOT+'/app/assets'):
    man=json.load(open(app+'/claudia.json'));B=open(app+'/claudia.bin','rb').read();nb=len(man['bones'])
    def arr(n):o,c,t=man['arrays'][n];return np.frombuffer(B,t,c,o)
    out={}
    for n in('body','top','pants','shoes'):
        V=arr(n+'.p').reshape(-1,3).astype(float);W=np.zeros((len(V),nb));np.add.at(W,(np.arange(len(V))[:,None],arr(n+'.si').reshape(-1,4)),arr(n+'.sw').reshape(-1,4)/255.);out[n]=(V,arr(n+'.i').reshape(-1,3).astype(int),W)
    out['tag']=arr('shoes.bind');return out
class Cutter:
    """runs the tank and shorts part of pipeline/clothes.py on the saved body"""
    def __init__(s):
        import meshlib;from scipy.spatial import cKDTree
        z=np.load(PIPE+'/stage1.npz');b=np.load(PIPE+'/body.npz');names=list(b['names']);g={k:getattr(meshlib,k) for k in dir(meshlib) if k[0]!='_'}
        sm=lambda e0,e1,x:(lambda t:t*t*(3-2*t))(np.clip((x-e0)/(e1-e0),0,1))
        g.update(np=np,json=json,BV=z['BV'],BT=z['BT'],BW=z['BW'],BN=z['BN'],rest=z['rest'],cut=float(z['cut']),names=names,ix={n:i for i,n in enumerate(names)},NB=len(names),LIFT=.036,sm=sm,tree=cKDTree(z['BV']),cKDTree=cKDTree);s.g=g
        a,b=open(PIPE+'/clothes.py').read().split('# ---- visible skin only')[0].split('# ---- shorts');s.code={'tank':compile(a,'clothes.py','exec'),'all':compile(a+b,'clothes.py','exec')}
        # the part of her body that can stand in front of the clothes
        k=(z['BV'][z['BT']][...,1].min(1)>.80);s.body=(z['BV'],z['BT'][k],z['BW'])
    def __call__(s,p,part='all'):
        M={'body':s.body};g=dict(s.g,CLOTH_SET=p,mesh=lambda n,V,T,W,uv=None,extra=None,N=None:M.__setitem__(n,(V,T,W)));exec(s.code[part],g);return M,g['CLOTH']
def render(out=OUT):
    subprocess.run(['node',ROOT+'/scoring/clothes_render_worker.mjs',out],check=True,cwd=ROOT);return json.load(open(out+'/views.json'))
def measure(out=OUT,app=ROOT+'/app/assets'):
    views=json.load(open(out+'/views.json'));M=from_assets(app);q=cut_scores(M,views);q.update(cloth_scores(out+'/bust.jpg',views['bust']));q.update(dark_scores(out+'/front.jpg',views['front'],M))
    V,T,_=M['shoes'];tag=M['tag'];knee=.551;far=V[:,0]>0;q['sock_top']=[SHANK['sock_top'],float(V[far&(tag>2.5)][:,1].max()/knee) if (tag>2.5).any() else 0.];s=far&(tag<2.5);q['shoe_length']=[SHANK['shoe_length'],float(np.ptp(V[s][:,2])/knee)];return q
FIT={'tank':['neck_rx','neck_ry','neck_yc','neck_p','arm_cx','arm_rx','arm_ry','arm_y','arm_p','tank_hem','tank_ease'],'shorts':['waist_side','waist_dip','leg_in','leg_rise']}
STEP={'neck_rx':.006,'neck_ry':.008,'neck_yc':.006,'neck_p':.3,'arm_cx':.006,'arm_rx':.006,'arm_ry':.010,'arm_y':.008,'arm_p':.4,'tank_hem':.008,'tank_ease':.002,'waist_side':.010,'waist_dip':.012,'leg_in':.005,'leg_rise':.012}
def fit():
    from scipy.optimize import minimize
    if not os.path.exists(OUT+'/views.json'):render()
    views=json.load(open(OUT+'/views.json'));cut=Cutter();saved=json.load(open(JSON)) if os.path.exists(JSON) else {};best=dict(saved.get('geometry',{}));_,best=cut(best);log={}
    for name,keys in FIT.items():
        x0=np.array([best[k] for k in keys]);st=np.array([STEP[k] for k in keys]);n=[0]
        def loss(u):
            p=dict(best,**dict(zip(keys,(x0+u*st).tolist())));n[0]+=1
            try:q=cut_scores(cut(p,'tank' if name=='tank' else 'all')[0],views,True)
            except Exception:return 9.
            if n[0]%20==0:print(name,n[0],{k:round(v,3) for k,v in q.items()},flush=True)
            # stay near the start: only move an edge when the photo asks for it
            l=(1-q['portrait_iou'])+q['neck_strap_edge_px']/25+(1-q['front_tank_iou'])*.7 if name=='tank' else 1-q['front_bottoms_iou'];return l+.0006*float((u**2).sum())
        a=loss(0*x0);sim=np.r_[np.zeros((1,len(keys))),np.eye(len(keys))];r=minimize(loss,0*x0,method='Nelder-Mead',options=dict(maxfev=140 if name=='tank' else 45,initial_simplex=sim,xatol=.03,fatol=2e-4))
        best.update(zip(keys,np.round(x0+r.x*st,5).tolist()));log[name]=[round(a,4),round(float(r.fun),4),n[0]];print(name,log[name],{k:best[k] for k in keys},flush=True)
    saved['geometry']=best;saved['fit']=log;json.dump(saved,open(JSON,'w'),indent=1)
if __name__=='__main__':
    a=sys.argv[1:] or ['measure']
    if a[0]=='fit':fit()
    elif a[0]=='measure':
        render();q=measure();s=json.dumps(q,indent=1);print(s)
        if len(a)>1:open(a[1],'w').write(s)
    elif a[0]=='picture':
        from clothes_picture import picture;picture(*a[1:])
