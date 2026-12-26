import numpy as np,sys
from PIL import Image
a=np.asarray(Image.open('crop_front.png').convert('RGB'),float);b=np.asarray(Image.open(sys.argv[1]).convert('RGB'),float)
for n,(x0,y0,x1,y1) in dict(cheekR=(320,520,390,600),cheekL=(530,520,590,600),chin=(420,710,500,745),neck=(400,800,520,860),lip=(420,665,500,685),nose=(440,480,475,540)).items():print(n,a[y0:y1,x0:x1].mean((0,1)).round(),b[y0:y1,x0:x1].mean((0,1)).round())
