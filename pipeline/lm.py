import mediapipe as mp,numpy as np,json
from PIL import Image,ImageDraw
from mediapipe.tasks import python as P
from mediapipe.tasks.python import vision as v
L=v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(base_options=P.BaseOptions(model_asset_path='face_landmarker.task'),output_face_blendshapes=True,output_facial_transformation_matrixes=True,min_face_detection_confidence=.2))
im=Image.open('site/claudia-face-sheet.png').convert('RGB');print(im.size)
im2=Image.open('site/claudia-reference-sheet.png').convert('RGB');k=im2.width/1900
crops={'front':(16,16,609,757),'q1':(813,26,984,368),'q2':(991,26,1162,368),'q3':(884,403,1126,771)}
for n,b in crops.items():
    c=im2.crop([int(x*k) for x in b]);c.save(f'crop_{n}.png')
    r=L.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.array(c)))
    if not r.face_landmarks:print(n,'none');continue
    p=np.array([[q.x*c.width,q.y*c.height,q.z*c.width] for q in r.face_landmarks[0]]);np.save(f'lm_{n}.npy',p)
    print(n,c.size,np.round(r.facial_transformation_matrixes[0],2).tolist());print([(b.category_name,round(b.score,2)) for b in r.face_blendshapes[0] if b.score>.15])
    d=ImageDraw.Draw(c)
    for x,y,_ in p:d.ellipse((x-1.5,y-1.5,x+1.5,y+1.5),fill=(0,255,0))
    c.save(f'lmv_{n}.png')
