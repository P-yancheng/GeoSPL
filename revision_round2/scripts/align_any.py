"""Orientation-agnostic vertical-axis attempt using geometry only; may abstain."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

def estimate_any(xyz, config):
    p=np.asarray(xyz,dtype=np.float64)
    grid=np.floor((p-p.min(axis=0))/config['voxel_m']).astype(np.int32)
    _,inv,count=np.unique(grid,axis=0,return_inverse=True,return_counts=True)
    centers=np.column_stack([np.bincount(inv,weights=p[:,j])/count for j in range(3)])
    if len(centers)>40000:centers=centers[np.linspace(0,len(centers)-1,40000,dtype=int)]
    tree=cKDTree(centers);_,idx=tree.query(centers,k=min(config['normal_k'],len(centers)))
    local=centers[idx];local-=local.mean(axis=1,keepdims=True);cov=np.einsum('nki,nkj->nij',local,local);eig,vec=np.linalg.eigh(cov);normal=vec[:,:,0]
    planar=(eig[:,1]/np.maximum(eig[:,2],1e-9)<.35)
    axes=np.linalg.eigh(normal[planar].T@normal[planar])[1]
    ranked=[]
    for j in range(3):
        axis=axes[:,j];proj=centers@axis;lo,hi=np.quantile(proj,[.02,.98]);surface=np.abs(normal@axis)>=config['surface_normal_cos']
        lower=int(np.count_nonzero(surface&(proj<=lo+config['extreme_support_band_m'])));upper=int(np.count_nonzero(surface&(proj>=hi-config['extreme_support_band_m'])))
        score=min(lower,upper)/max(hi-lo,.1);ranked.append({'axis':axis,'lower':lower,'upper':upper,'score':float(score),'extent_m':float(hi-lo)})
    ranked.sort(key=lambda a:a['score'],reverse=True)
    top,runner=ranked[:2];ratio=top['score']/max(runner['score'],1e-9);sign_ratio=max(top['lower'],top['upper'])/max(1,min(top['lower'],top['upper']))
    reason=[]
    if min(top['lower'],top['upper'])<config['minimum_side_support']:reason.append('insufficient_two_sided_support')
    if ratio<config['minimum_candidate_score_ratio']:reason.append('axis_ambiguity')
    if sign_ratio<config['minimum_sign_support_ratio']:reason.append('sign_ambiguity')
    up=top['axis'].copy()
    # Choose the orientation with stronger plane support at the lower extreme.
    if top['lower']<top['upper']:up=-up
    target=np.array([0.,0.,1.]);cross=np.cross(up,target);norm=np.linalg.norm(cross)
    rot=Rotation.from_rotvec(cross/norm*np.arccos(np.clip(up@target,-1,1))) if norm>1e-10 else Rotation.identity()
    aligned=rot.apply(p).astype(np.float32)
    diag={'up_raw':up.tolist(),'axis_score_ratio':float(ratio),'sign_support_ratio':float(sign_ratio),'candidate_scores':[{'lower':r['lower'],'upper':r['upper'],'score':r['score'],'extent_m':r['extent_m']} for r in ranked],'rejected':bool(reason),'reject_reasons':reason,'normal_samples':int(len(centers))}
    return aligned,diag
