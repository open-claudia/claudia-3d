# Her proportions below the neck (issue #42): one smooth reshape of the finished rest-pose body, every garment and the
# joints, so layers keep their spacing. The head, neck join and hair are not touched, and no height changes but the
# trapezius. Run by assets.py, which provides np, names, rest and sm. Sizes in metres.
from scipy.interpolate import PchipInterpolator as _curve
SHOULDER=.016     # each shoulder, and the whole arm with it, moves out this far
TRAP=.009         # fills the slope from the side of the neck to the shoulder
# share added to thickness, by height on the legs (hip 0.96, knee 0.55, ankle 0.11) ...
_leg=_curve([.27,.35,.44,.52,.56,.62,.70,.79,.86,.93],[0,.04,.085,.01,-.015,-.035,.035,.075,.03,0])
# ... and by place along the arm: 0 shoulder, 1 elbow, 2 wrist
_arm=_curve([0,.35,.75,1,1.3,1.7,2],[0,.10,.07,.035,.10,.04,0])
_group=lambda f:np.array([f(n) for n in names])
_isarm=_group(lambda n:n.startswith(('arm','fore','twist','hand')) or (n[0]=='f' and n[1].isdigit()))
_isleg=_group(lambda n:n.startswith(('thigh','shin','foot','toe')))
_J=np.array(rest)   # the joints as they were
def _radial(V,joints,amount,at):
    """thicken round the bone line through joints; returns the move of each point"""
    best=np.full(len(V),9e9);move=np.zeros_like(V)
    for k,(a,b) in enumerate(zip(joints[:-1],joints[1:])):
        d=b-a;t=np.clip((V-a)@d/(d@d),0,1);r=V-(a+t[:,None]*d);l=np.linalg.norm(r,axis=1);m=l<best;best[m]=l[m]
        move[m]=(r*amount(at(k,t))[:,None])[m]
    return move
def shape(V,W):
    V=np.array(V,float);x,y,z=V.T;ax=np.abs(x);aw=W[:,_isarm].sum(1);lw=W[:,_isleg].sum(1);out=V.copy()
    for s,sd in(('L',1),('R',-1)):
        j=lambda *n:[_J[ix[k+s]] for k in n];side=x*sd>0
        out+=_radial(V,j('arm','fore','hand'),_arm,lambda k,t:k+t)*(aw*side)[:,None]
        out+=_radial(V,j('thigh','shin','foot'),_leg,lambda k,t:np.clip(y,.27,.93))*(lw*side*(y>.27)*(y<.93))[:,None]
    torso=np.clip(1-aw,0,1)
    # waist and ribs: a gentler curve; hips: a rounder turn into the thighs
    wide=.075*np.exp(-((y-1.165)/.095)**2)+.028*np.exp(-((y-.90)/.055)**2)
    deep=.035*np.exp(-((y-1.17)/.09)**2)
    out[:,0]+=x*wide*torso;out[:,2]+=(z-.035)*deep*torso
    out[:,0]+=np.sign(x)*SHOULDER*(aw+torso*sm(.05,.165,ax)*sm(1.24,1.38,y))
    out[:,1]+=TRAP*torso*np.exp(-((ax-.105)/.038)**2)*sm(.058,.092,ax)*sm(1.42,1.455,y)*(1-sm(1.50,1.52,y))
    return out
def follow_collar(V,photo_):
    """the tank moves as the skin under it does once the page has reshaped the collar (fit_neck, clothes.py)"""
    was=fit_neck(V0,photo_);move=fit_neck(shape(V0,W0),photo_)-was;d,i=cKDTree(was).query(V,k=8);w=1/(d+1e-3)**2
    return V+(move[i]*w[...,None]).sum(1)/w.sum(1,keepdims=True)
def shape_joints(P):
    P=np.array(P,float)
    for n,i in ix.items():
        if n.startswith(('arm','fore','twist','hand')) or (n[0]=='f' and n[1].isdigit()):P[i,0]+=np.sign(P[i,0])*SHOULDER
    return P
