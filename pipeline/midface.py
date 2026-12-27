"""Wraps the outer eye sockets, temples and upper cheeks back round the head, and lifts the brow tails.

Two smooth left-right symmetric fields over the face, given as millimetres on a grid of knots:
  wrap  how far back a point moves. It slides along the front portrait's own sight line, so the
        front view keeps its shape while the three-quarter and side views change.
  lift  how far up a point moves. The front portrait asks for this one too.
Both are held at zero on the outside knots. scoring/tune_midface.py fits them and writes scoring/tuned_midface.json.
assets.py applies them to the finished head, eyelids, sockets and lashes included, but never to the eyeballs."""
import json,os,pathlib
import numpy as np

HERE=pathlib.Path(__file__).resolve().parent
JSON=pathlib.Path(os.environ.get('MIDFACE_JSON',HERE.parent/'scoring'/'tuned_midface.json'))
# metres: distance from the middle of the face, and height
WRAP_X=[.040,.047,.054,.061,.068,.076,.086];WRAP_Y=[1.735,1.715,1.698,1.684,1.671,1.658,1.644,1.626]
LIFT_X=[.032,.041,.050,.059,.068,.080];LIFT_Y=[1.722,1.704,1.692,1.681,1.670,1.657]
# the wrap runs on past its last knot towards the ear, and fades out with depth instead
DEPTH=(-.005,.040)
EYEBALLS=(21451,24591)

def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0,1);return t*t*(3-2*t)
def hats(knots,at):
    """Cubic bumps, one for each inside knot; zero past the first and last."""
    k=np.asarray(knots,float);at=np.asarray(at,float);sign=1 if k[-1]>k[0] else -1;k=k*sign;at=at*sign;out=np.zeros((len(at),len(k)-2))
    for i in range(1,len(k)-1):
        t=np.interp(at,[k[i-1],k[i],k[i+1]],[-1,0,1]);out[:,i-1]=(1-np.abs(t))**2*(1+2*np.abs(t))
    return out
def basis(P):
    """How much each knot moves each point: (points, wrap knots), (points, lift knots)."""
    x,y,z=np.abs(P[:,0]),P[:,1],P[:,2]
    wx=hats(WRAP_X,np.minimum(x,WRAP_X[-2]))*smooth(*DEPTH,z)[:,None];wy=hats(WRAP_Y,y);lx=hats(LIFT_X,x)*smooth(.03,.06,z)[:,None];ly=hats(LIFT_Y,y)
    return np.einsum('ni,nj->nij',wx,wy).reshape(len(P),-1),np.einsum('ni,nj->nij',lx,ly).reshape(len(P),-1)
SHAPE=(len(WRAP_X)-2,len(WRAP_Y)-2),(len(LIFT_X)-2,len(LIFT_Y)-2)

def move(P,wrap,lift,eye,parts=None):
    """P: points in metres where the finished head stands. eye: the front portrait's camera."""
    a,b=parts or basis(P);dz=-(a@np.ravel(wrap))/1000;Q=np.array(P,float);Q+=(Q-eye)*(dz/(Q[:,2]-eye[2]))[:,None];Q[:,1]+=(b@np.ravel(lift))/1000;return Q
def sculpt(P,eye,path=JSON):
    if not path.exists():return P
    s=json.loads(path.read_text());Q=move(P,s['wrap'],s['lift'],np.asarray(eye));lo,hi=EYEBALLS;Q[lo:hi]=P[lo:hi]
    print('midface wrap up to %.1f mm, lift up to %.1f mm'%(np.max(s['wrap']),np.max(s['lift'])));return Q
