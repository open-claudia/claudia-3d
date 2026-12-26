import mediapipe as mp,numpy as np,sys
from PIL import Image,ImageDraw
from mediapipe.tasks import python as P
from mediapipe.tasks.python import vision as v
L=v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(base_options=P.BaseOptions(model_asset_path='face_landmarker.task'),min_face_detection_confidence=.2))
def lm(f):
    c=np.array(Image.open(f).convert('RGB'))[:1123,:899].copy();r=L.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=c));return np.array([[q.x*c.shape[1],q.y*c.shape[0]] for q in r.face_landmarks[0]])
A=lm('crop_front.png');B=lm(sys.argv[1]);np.save('t/lmA.npy',A);np.save('t/lmB.npy',B)
S={'oval':[234,93,132,58,172,136,150,149,176,148,152,377,400,378,379,365,397,288,361,323,454],'browR':[70,63,105,66,107,46,53,52,65,55],'browL':[300,293,334,296,336,276,283,282,295,285],'eyeR':[33,160,159,158,133,153,145,144],'eyeL':[263,387,386,385,362,380,374,373],'irisR':[468,469,470,471,472],'irisL':[473,474,475,476,477],'nose':[1,2,4,5,98,327,64,294,48,278,168],'lips':[61,0,291,17,13,14,37,267,84,314]}
for k,i in S.items():print(k,np.round((B-A)[i],1).tolist())
I=Image.open('crop_front.png').convert('RGB');R=Image.open(sys.argv[1]).convert('RGB').crop((0,0,899,1123))
for im,p,q in((I,A,B),(R,A,B)):
    d=ImageDraw.Draw(im)
    for i in sum(S.values(),[]):
        d.ellipse((*(p[i]-2),*(p[i]+2)),fill=(0,255,0));d.ellipse((*(q[i]-2),*(q[i]+2)),fill=(255,0,255));d.line([tuple(p[i]),tuple(q[i])],fill=(255,255,0))
b=(210,330,690,800);o=Image.new('RGB',(1920,940));o.paste(I.crop(b).resize((960,940)),(0,0));o.paste(R.crop(b).resize((960,940)),(960,0));o.save('t/lmc.jpg')
