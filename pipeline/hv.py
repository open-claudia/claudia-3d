# quick look: strands drawn through the sheet camera, front / side / back
import numpy as np,json
from PIL import Image,ImageDraw
h=np.load('hair.npz');Y=h['Y'][:9000]+[0,.02,0];c=json.load(open('../app/assets/claudia.json'))['cam'];st=h['streak'][:9000];o=np.argsort(h['layer'][:9000])
fw=np.array(c['fwd']);up=np.array(c['up']);ri=np.cross(fw,up)
im=[]
s=np.load('stage1.npz');P=s['full'][:11248].copy();P[:,1]+=.02
for deg in(0,55,90,180):
    a=np.radians(-deg);Rm=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]);pv=np.array([0,1.68,.02])
    def pr(X):
        q=(X-pv)@Rm.T+pv-c['pos'];z=q@fw;return np.stack([q@ri/z*c['focal']+c['cx'],-(q@up)/z*c['focal']+c['cy']],-1)
    I=Image.open('crop_front.png').convert('RGB') if deg==0 else Image.new('RGB',(899,1123),(170,175,178));d=ImageDraw.Draw(I)
    base=(np.stack([Y,Y],0)*0)
    q=pr(Y);z=((Y-pv)@Rm.T)[...,2].mean(1);dpt=np.argsort(z)
    if deg:
        for x,y in pr(P)[(P@np.array([0,0,0])==0)]:d.ellipse((x-3,y-3,x+3,y+3),fill=(225,185,165))
    for i in dpt:
        l=int(40+90*((i*37)%97)/97);d.line([tuple(p) for p in q[i]],fill=(217,100,60) if st[i] else (l//2,l//2,l//2+6),width=1)
    im.append(np.asarray(I))
Image.fromarray(np.concatenate([np.asarray(Image.open('crop_front.png').convert('RGB'))]+im,1)).resize((2250,562)).save('t/hv.jpg')
