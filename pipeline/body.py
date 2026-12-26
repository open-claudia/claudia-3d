import numpy as np,json,glob
B='mh/makehuman/data/';T=B+'targets/'
V=[];vt=[];F=[];FT=[];G=[];g=None
for l in open(B+'3dobjs/base.obj'):
    s=l.split()
    if not s:continue
    if s[0]=='v':V.append(s[1:4])
    elif s[0]=='vt':vt.append(s[1:3])
    elif s[0]=='g':g=s[1]
    elif s[0]=='f':
        a=[x.split('/') for x in s[1:]]
        F.append(([int(x[0])-1 for x in a]+[-1])[:4]);FT.append(([int(x[1])-1 for x in a]+[-1])[:4]);G.append(g)
V=np.array(V,float);F=np.array(F);FT=np.array(FT);G=np.array(G)
def tgt(p,k):
    global V
    d=np.array([l.split() for l in open(T+p+'.target') if l.strip() and l[0]!='#'],float)
    if not len(d):return
    V[d[:,0].astype(int)]+=k*d[:,1:]
M='macrodetails/'
tgt(M+'caucasian-female-young',1)
tgt(M+'universal-female-young-averagemuscle-averageweight',.45);tgt(M+'universal-female-young-averagemuscle-minweight',.55)
import os
for p,k in[(M+'height/female-young-averagemuscle-averageweight-maxheight',.18),(M+'height/female-young-averagemuscle-minweight-maxheight',.2),
 (M+'proportions/female-young-averagemuscle-averageweight-idealproportions',.4),(M+'proportions/female-young-averagemuscle-minweight-idealproportions',.4),
 ('breast/female-young-averagemuscle-averageweight-mincup-averagefirmness',.25),('breast/female-young-averagemuscle-minweight-mincup-averagefirmness',.3)]:
    if os.path.exists(T+p+'.target'):tgt(p,k)
    else:print('missing',p)
V*=.1*.915
sk=json.load(open(B+'rigs/default.mhskel'));W=json.load(open(B+'rigs/default_weights.mhw'))['weights']
J={k:V[v].mean(0) for k,v in sk['joints'].items()}
head=lambda b:J[sk['bones'][b]['head']];tail=lambda b:J[sk['bones'][b]['tail']]
y0=V[F[G=='body'][:,:3].ravel()][:,1].min()
print('height',V[F[G=='body'].ravel()][:,1].max()-y0)
bones=[('hips',None,'root'),('spine','hips','spine05'),('spine1','spine','spine03'),('chest','spine1','spine01'),('neck','chest','neck01'),('head','neck','head')]
for s in 'LR':
    bones+=[(f'clav{s}','chest',f'clavicle.{s}'),(f'arm{s}',f'clav{s}',f'upperarm01.{s}'),(f'fore{s}',f'arm{s}',f'lowerarm01.{s}'),(f'twist{s}',f'fore{s}',f'lowerarm02.{s}'),(f'hand{s}',f'twist{s}',f'wrist.{s}')]
    for f in range(1,6):
        for k in(1,2,3):bones.append((f'f{f}{k}{s}',f'f{f}{k-1}{s}' if k>1 else f'hand{s}',f'finger{f}-{k}.{s}'))
    bones+=[(f'thigh{s}','hips',f'upperleg01.{s}'),(f'shin{s}',f'thigh{s}',f'lowerleg01.{s}'),(f'foot{s}',f'shin{s}',f'foot.{s}'),(f'toe{s}',f'foot{s}',f'toe2-1.{s}')]
names=[b[0] for b in bones];ix={n:i for i,n in enumerate(names)}
mh2={}
def anc(b):
    d={'root':'hips','pelvis.L':'hips','pelvis.R':'hips','spine05':'spine','spine04':'spine','spine03':'spine1','spine02':'spine1','spine01':'chest','neck01':'neck','neck02':'neck','neck03':'neck','head':'head','breast.L':'chest','breast.R':'chest'}
    if b in d:return d[b]
    s=b[-1] if b[-2:-1]=='.' else ''
    r=b[:-2] if s else b
    m={'clavicle':'clav','shoulder01':'clav','upperarm01':'arm','upperarm02':'arm','lowerarm01':'fore','lowerarm02':'twist','wrist':'hand','upperleg01':'thigh','upperleg02':'thigh','lowerleg01':'shin','lowerleg02':'shin','foot':'foot'}
    if r in m:return m[r]+s
    if r.startswith('metacarpal'):return 'hand'+s
    if r.startswith('finger'):return 'f'+r[6]+r[8]+s
    if r.startswith('toe'):return 'toe'+s
    return 'head'
WM=np.zeros((len(V),len(names)))
for b,l in W.items():
    for i,w in l:WM[i,ix[anc(b)]]+=w
WM/=np.maximum(WM.sum(1,keepdims=True),1e-9)
rest=np.array([head(b[2]) for b in bones]);V[:,1]-=y0;rest[:,1]-=y0
for k in J:J[k]=J[k]-[0,y0,0]
par=np.array([ix[b[1]] if b[1] else -1 for b in bones])
print({n:np.round(rest[ix[n]],3).tolist() for n in('hips','chest','neck','head','armL','foreL','handL','thighL','shinL','footL','toeL','f23L')})
print('eyes',J.get('l-eye'),[k for k in J if 'eye' in k][:4])
np.savez('body.npz',V=V,F=F,FT=FT,G=G,vt=np.array(vt,float),W=WM,rest=rest,par=par,names=np.array(names),tipL=np.array([J[sk['bones'][f'finger{f}-3.L']['tail']] for f in range(1,6)]),eyeL=head('eye.L'),eyeR=head('eye.R'),headtop=J[sk['bones']['head']['tail']])
for h in('helper-tights','helper-skirt','body'):
    q=V[np.unique(F[G==h])];print(h,len(q),q.min(0),q.max(0))
