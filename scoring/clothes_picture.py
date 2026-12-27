"""Photo beside render for each view: upper body, then full body. Called by tune_clothes.py picture."""
import json
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
def picture(before,after,out):
    import tune_clothes as t
    H=760;W=600;paper=(246,245,241);ink=(24,24,26)
    def font(n,b=False):
        try:return ImageFont.truetype('/System/Library/Fonts/HelveticaNeue.ttc',n,index=1 if b else 0)
        except OSError:return ImageFont.load_default(n)
    P=lambda n:Image.fromarray(cv2.cvtColor(t.photo(n),cv2.COLOR_BGR2RGB));R=lambda d,n:Image.open(f'{d}/{n}.jpg').convert('RGB')
    def box(im,cx,cy,h):   # centre and height as parts of the picture, cut to the cell's shape
        h*=im.height;w=h*W/H;x,y=cx*im.width-w/2,cy*im.height-h/2;c=im.crop([int(x),int(y),int(x+w),int(y+h)])
        if x<0 or x+w>im.width or y<0 or y+h>im.height:   # carry the backdrop on past the edge of the photo
            a=np.array(im);q=[max(0,int(-x)),max(0,int(x+w)-im.width),max(0,int(-y)),max(0,int(y+h)-im.height)];b=cv2.copyMakeBorder(a,q[2],q[3],q[0],q[1],cv2.BORDER_REPLICATE);c=Image.fromarray(b).crop([int(x)+q[0],int(y)+q[2],int(x)+q[0]+int(w),int(y)+q[2]+int(h)])
        return c.resize((W,H),Image.LANCZOS)
    S=json.load(open(t.ROOT+'/scoring/clothes_picture.json'));rows=S['rows'];gap=18;lab=44;top=150;cw=W*3+gap*2;C=Image.new('RGB',(cw+80,top+len(rows)*(H+lab+14)+30),paper);d=ImageDraw.Draw(C)
    d.text((40,28),"Claudia's outfit: photo reference and 3D model",font=font(38,1),fill=ink)
    for i,n in enumerate(('Photo reference','3D model, before','3D model, now')):d.text((40+i*(W+gap)+W/2,112),n,font=font(26,1),fill=ink,anchor='mm')
    y=top
    for r in rows:
        d.text((40,y+8),r['name'],font=font(22,1),fill=ink);y+=lab
        for i,(im,b) in enumerate(((P(r['photo']),r['photo_box']),(R(before,r['view']),r['box']),(R(after,r['view']),r['box']))):C.paste(box(im,*b),(40+i*(W+gap),y))
        y+=H+14
    C.save(out);print(out,C.size)
