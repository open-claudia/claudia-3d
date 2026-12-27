import numpy as np,glob,os,json
from concurrent.futures import ProcessPoolExecutor
D='fk/FaceXModel/'
def v(p):
    return np.array([l.split()[1:4] for l in open(p) if l.startswith('v ')],np.float32)
if __name__=='__main__':
    p=D+'generic_neutral_mesh.obj'
    V=v(p);vt=[];F=[];FT=[];M=[]
    for l in open(p):
        if l.startswith('vt '):vt.append(l.split()[1:3])
        elif l.startswith('usemtl'):cur=l.split()[1]
        elif l.startswith('f '):
            a=[x.split('/') for x in l.split()[1:]]
            F.append([int(x[0])-1 for x in a]+([-1] if len(a)==3 else []));FT.append([int(x[1])-1 for x in a]+([-1] if len(a)==3 else []));M.append(cur)
    print(V.shape,len(vt),len(F),set(M),V.min(0),V.max(0))
    names=sorted(os.path.basename(x)[:-4] for x in glob.glob(D+'*.obj'));names.remove('generic_neutral_mesh')
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(v,[D+n+'.obj' for n in names]))
    ids=np.stack([r-V for n,r in zip(names,R) if n.startswith('identity')])
    en=[n for n in names if not n.startswith('identity')];ex_=np.stack([r-V for n,r in zip(names,R) if not n.startswith('identity')])
    np.savez_compressed('ict.npz',V=V,vt=np.array(vt,np.float32),F=np.array(F),FT=np.array(FT),M=np.array(M),ids=ids,en=np.array(en),ex=ex_)
    print(ids.shape,ex_.shape,np.abs(ids).max((1,2))[:8],en)
