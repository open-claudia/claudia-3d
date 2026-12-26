import mediapipe as mp,numpy as np,sys
from PIL import Image,ImageDraw
from mediapipe.tasks import python as P
from mediapipe.tasks.python import vision as v
L=v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(base_options=P.BaseOptions(model_asset_path='face_landmarker.task'),min_face_detection_confidence=.2))
c=Image.open(sys.argv[1]).convert('RGB');r=L.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.array(c)))
p=np.array([[q.x*c.width,q.y*c.height,q.z*c.width] for q in r.face_landmarks[0]]);np.save(sys.argv[2],p)
d=ImageDraw.Draw(c)
for x,y,_ in p:d.ellipse((x-1.5,y-1.5,x+1.5,y+1.5),fill=(0,255,0))
c.save(sys.argv[2]+'.png')
