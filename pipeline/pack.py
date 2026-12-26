import base64,re
tot=0
for n,f in(('claudia','../app/assets/claudia.bin'),('motion','../app/assets/motion.bin')):
    s='"'+base64.b64encode(open(f,'rb').read()).decode()+'"';open(f'../app/assets/{n}.data.json','w').write(s);tot+=len(s)
p='../app/studio.js';j=open(p).read();j=re.sub(r"const total = [\d +]+;",f"const total = {tot};",j);open(p,'w').write(j);print('bytes',tot)
