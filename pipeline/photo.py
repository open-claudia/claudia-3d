# Skin colour measured from the face-on portrait of her sheet, with the flash's shading divided out.
from scipy.ndimage import gaussian_filter as G2,map_coordinates as MC,binary_erosion,binary_dilation,binary_closing
import json
cam=json.load(open('../app/assets/claudia.json'))['cam'];cp_=np.array(cam['pos']);fw=np.array(cam['fwd']);up_=np.array(cam['up']);ri=np.cross(fw,up_)
def proj(X):
    q=X+[0,.020,0]-cp_;z=q@fw;return q@ri/z*cam['focal']+cam['cx'],-(q@up_)/z*cam['focal']+cam['cy'],z
I=np.asarray(Image.open('crop_front.png').convert('RGB'),np.float32)/255;lin=I**2.2;Hh,Ww=I.shape[:2]
lum=I@np.array([.3,.59,.11]);yy,xx=np.mgrid[:Hh,:Ww]
# visible skin: warm and not dark; hair, brows, eyes, streak and lashes are cut out
sat=(I[...,0]-I[...,2])
def poly(ids,g=0):
    X=LM[ids];ok_=~np.isnan(X).any(1);u,v,_=proj(X[ok_]);im_=Image.new('L',(Ww,Hh));ImageDraw.Draw(im_).polygon(list(zip(u,v)),fill=255);m_=np.asarray(im_)>0;return binary_dilation(m_,iterations=g) if g else m_
eye=poly([33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7],3)|poly([263,466,388,387,386,385,384,398,362,382,381,380,374,373,390,249],3)
lip=poly([61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146],4)
hs=G2(lum,1.2);dark=hs<.33
u5,v5,_=proj(LM[[5]]);u5,v5=u5[0],v5[0];by=proj(LM[[105,334,107,336]])[1]
orange=(I[...,0]-I[...,2]>.42)&(yy<by.max()+30)&(xx>u5+10)
hairy=(yy<by.min()+44)&((hs<.44)|orange)|orange|((yy<by.min()+44)&(G2(np.abs(lum-G2(lum,2)),1.5)>.02))
bad_=binary_dilation(dark&~lip&(yy<v5+60),iterations=5)|binary_dilation(hairy,iterations=6)
ok_=(hs>.30)&~bad_&~binary_dilation(eye,iterations=9)&(sat>.03)
# freckles are darker than the cheek but must stay
face_=(yy>by.max()+48)&(yy<proj(LM[[152]])[1][0]-6)&(np.abs(xx-u5)<150);ok_|=face_&(hs>.2)&~binary_dilation(eye,iterations=9)
ok_=binary_erosion(ok_,iterations=2)
Image.fromarray((I*255*(.25+.75*ok_[...,None])).astype(np.uint8)).save('t/ph_mask.png')
w_=ok_.astype(np.float32)
def nc(a,s_,m_=w_):return np.stack([G2(a[...,c]*m_,s_) for c in range(3)],-1)/(G2(m_,s_)[...,None]+1e-4)
nl=w_*(1-lip)
# shading = broad luminance; keep what is finer than a cheek
L0=lin@np.array([.25,.6,.15]);sh=(G2(L0*nl,34)/(G2(nl,34)+1e-4));mean=(lin*nl[...,None]).sum((0,1))/nl.sum()
sh2=(G2(L0*nl,13)/(G2(nl,13)+1e-4));shade=sh**.55*sh2**.42
alb=lin/np.maximum(shade,1e-3)[...,None]*(mean@np.array([.25,.6,.15]))**.92
# pull specular glints back to the skin around them
ref=nc(alb,5,nl);ex_=np.maximum((alb-ref)@np.array([.25,.6,.15])-.012,0);lr=nc(alb,7,w_*lip);le=np.maximum((alb-lr)@np.array([.25,.6,.15])-.004,0);alb=np.where((lip)[...,None],alb-le[...,None]*.85,alb-ex_[...,None]*.95)
# even out what is left of the light: broad colour goes to one skin tone, blush and freckles stay
jaw=G2(nl,9);nl2=nl*(jaw>.86);t_=np.array(json.load(open('tone.json')));b1=nc(alb,24,nl2);b2=nc(alb,60,nl2);bl=np.where((G2(nl2,24)>.03)[...,None],b1,b2)
alb=alb*(np.array([1,.6,.45])*.55/np.maximum(bl,1e-3))**.86;nl=nl2;w_=w_*(jaw+G2(lip*1.,9)>.86)
det=nc(alb,7,nl);alb=np.where((lip)[...,None],alb,det*np.clip(alb/np.maximum(det,1e-3),.3,2)**1.35)
low=nc(alb,26,nl);hole=1-np.clip(G2(w_,2.5)*1.15-.1,0,1);low=np.where((G2(nl,26)>.02)[...,None],low,np.array([1,.6,.45])*.55);fill=alb*(1-hole[...,None])+low*hole[...,None]
gain=t_/(np.array([1,.6,.45])*.55)*1. if True else t_/np.array([1,.6,.45])/.55*t_[0]/t_[0];print('photo gain',gain);fill=np.clip(fill*gain,0,1)
u_,v_,z_=proj(PC[y,x]);inside=(u_>2)&(u_<Ww-3)&(v_>2)&(v_<Hh-3)
zb=np.full((Hh//2+1,Ww//2+1),9.);np.minimum.at(zb,((v_[inside]//2).astype(int),(u_[inside]//2).astype(int)),z_[inside])
from scipy.ndimage import minimum_filter;zb=minimum_filter(zb,3)
seen=np.zeros(len(p));seen[inside]=z_[inside]<zb[(v_[inside]//2).astype(int),(u_[inside]//2).astype(int)]+.004
view=-(NM[y,x]@fw);a_=np.clip((view-.34)/.36,0,1);a_=a_*a_*(3-2*a_)*seen*(p[:,1]>1.535)
am=np.zeros((W,2*W),np.float32);am[y,x]=a_;hm=HM.astype(np.float32);am=G2(am,3)/(G2(hm,3)+1e-4);am=np.minimum(am[y,x],1)*sm(1.535,1.56,p[:,1])
S_=lambda im_:np.stack([MC(im_[...,c],[v_,u_],order=1,mode='nearest') for c in range(3)],1)
pc=np.clip(S_(fill),0,1)**(1/2.2);hol=MC(hole,[v_,u_],order=1,mode='nearest')
tone=t_**(1/2.2)
# painted freckles, brows and lids stay where the photo has hair or an eye
paint=col/base*tone;brow_=np.clip(samp('brow')*.95+samp('soft')*.35+samp('ey')*.9,0,1)*face;free=pc*(1-hol[:,None])+(pc*(col/base)**.8)*hol[:,None]
free=free*(1-brow_[:,None])+np.minimum(paint,free)*brow_[:,None]
col=paint*(1-am[:,None])+free*am[:,None];photo_a=am*(1-hol)
Image.fromarray((np.clip(fill,0,1)**(1/2.2)*255).astype(np.uint8)).save('t/ph_fill.png');print('photo used on',am.mean(),'tone',tone*255)
