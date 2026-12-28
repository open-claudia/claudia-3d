# ambient visibility at rest: look at every vertex from 128 directions and count how often it is seen
def _bake():
    _h=np.load('hair.npz');_hp=(_h['Y'][:,::2]+[0,NECK,0]).reshape(-1,3);_r=np.random.default_rng(3)
    def _pts(V,T,sp=.0030):
        a=V[T];ar=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)/2;n=int(ar.sum()/sp**2*1.6);f=_r.choice(len(T),n,p=ar/ar.sum());u=_r.random((n,2));m=u.sum(1)>1;u[m]=1-u[m]
        return a[f,0]*(1-u.sum(1))[:,None]+a[f,1]*u[:,:1]+a[f,2]*u[:,1:]
    _solid=['h_skin','h_teeth','body','top','pants','shoes','socks'];_oc={k:_pts(*MESH[k]) for k in _solid+['coat','jacket','trousers','bra','briefs']}
    _bare=np.concatenate([_oc[k] for k in('h_skin','h_teeth','body')]+[_hp])   # nothing worn: no clothing shadows on her skin
    _A=np.concatenate([_oc[k] for k in _solid]+[_hp]);_B=np.concatenate([_A,_oc['coat']]);print('ao occluders',len(_B))
    _i=np.arange(128)+.5;_ph=np.arccos(1-2*_i/128);_th=np.pi*(1+5**.5)*_i;_D=np.c_[np.cos(_th)*np.sin(_ph),np.cos(_ph),np.sin(_th)*np.sin(_ph)];_D=_D[_D[:,1]>-.75]
    _CS=.0045
    _J=np.concatenate([_A,_oc['jacket']]);_L=np.concatenate([_oc[k] for k in('body','trousers','shoes')])   # the swapped garments are shaded as they are worn
    for _names,_O in((['h_skin','h_mouth','h_gums','h_teeth','body','top','pants','shoes','socks'],_A),(['coat'],_B),(['jacket'],_J),(['trousers'],_L),(['body','bra','briefs'],_bare),(['footsocks'],np.concatenate([_pts(*MESH['footsocks']),_oc['body'],_hp]))):
        _V=[MESH[k][0] for k in _names];_X=np.concatenate(_V);_N=np.concatenate([normals(*MESH[k]) for k in _names]);_s=np.zeros(len(_X));_w=np.zeros(len(_X))
        if _names in(['coat'],['jacket']):_X=_X+_N*.004
        for d_ in _D:
            a=np.cross(d_,[0,1,.01]);a/=np.linalg.norm(a);b=np.cross(d_,a);lo_=np.array([(_O@a).min(),(_O@b).min()])-.05
            ij=((np.c_[_O@a,_O@b]-lo_)/_CS).astype(int);sh_=ij.max(0)+30;zb_=np.full(sh_,-9.);np.maximum.at(zb_,(ij[:,0],ij[:,1]),_O@d_)
            q=((np.c_[_X@a,_X@b]-lo_)/_CS).astype(int).clip(0,sh_-1);c_=np.maximum(_N@d_,0);_s+=c_*(zb_[q[:,0],q[:,1]]<_X@d_+.011);_w+=c_
        ao_=_s/np.maximum(_w,1e-6);k0=0
        for k,v_ in zip(_names,_V):
            q=ao_[k0:k0+len(v_)];T_=MESH[k][1];k0+=len(v_);e_=np.concatenate([T_[:,[0,1]],T_[:,[1,2]],T_[:,[2,0]]]);dg=np.bincount(e_.ravel(),minlength=len(v_));bare_=_O is _bare
            if k=='body' and not bare_:   # skin under cloth is near black; carry the open skin's value under each edge so none of it bleeds out
                known=SU[:,:3].max(1)<=0;e2=np.concatenate([e_,e_[:,::-1]])
                for _ in range(6):
                    s2=np.bincount(e2[:,0],(q*known)[e2[:,1]],len(v_));n2=np.bincount(e2[:,0],known[e2[:,1]],len(v_));new_=~known&(n2>0);q[new_]=s2[new_]/n2[new_];known|=new_
            for _ in range(4):q=.4*q+.6*(np.bincount(e_[:,0],q[e_[:,1]],len(v_))+np.bincount(e_[:,1],q[e_[:,0]],len(v_)))/np.maximum(dg,1)
            if k=='coat':   # the coat is dark right beside the lapel that lies on it
                Le=np.concatenate(LAPEL);m_=np.arange(len(v_))<len(CV);dd_=cKDTree(Le).query(v_)[0];q=np.where(m_,q*(.30+.70*np.clip(dd_/.012,0,1)),q)
            name_=k+('.bare' if bare_ and k=='body' else '.ao');print('ao',name_,np.percentile(q,[2,25,50,75,98]).round(2));put(name_,np.round(np.clip(q,.45 if k=='top' else 0,1)*255),'uint8')
    
_bake()
