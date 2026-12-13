"""Dev-only Manhattan-normal clustering with a physical vertical-span prior."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

def estimate_any_v2(xyz,config):
    p=np.asarray(xyz,dtype=np.float64);grid=np.floor((p-p.min(axis=0))/config['voxel_m']).astype(np.int32)
    _,inv,count=np.unique(grid,axis=0,return_inverse=True,return_counts=True)
    centers=np.column_stack([np.bincount(inv,weights=p[:,j])/count for j in range(3)])
    if len(centers)>40000:centers=centers[np.linspace(0,len(centers)-1,40000,dtype=int)]
    tree=cKDTree(centers);_,idx=tree.query(centers,k=min(config['normal_k'],len(centers)))
    local=centers[idx];local-=local.mean(axis=1,keepdims=True);cov=np.einsum('nki,nkj->nij',local,local);eig,vec=np.linalg.eigh(cov);normal=vec[:,:,0]
    planar=normal[eig[:,1]/np.maximum(eig[:,2],1e-9)<.35]
    if len(planar)<100:return None,{'rejected':True,'reasons':['insufficient_planar_normals']}
    candidates=planar[np.linspace(0,len(planar)-1,min(config['candidate_count'],len(planar)),dtype=int)]
    remaining=candidates.copy();clusters=[]
    for _ in range(3):
        if len(remaining)==0:break
        support=np.zeros(len(remaining),np.int32)
        for start in range(0,len(remaining),50):
            dot=np.abs(planar@remaining[start:start+50].T);support[start:start+50]=(dot>=config['normal_cluster_cos']).sum(axis=0)
        seed=remaining[np.argmax(support)];mask=np.abs(planar@seed)>=config['normal_cluster_cos'];member=planar[mask].copy();member[member@seed<0]*=-1;axis=member.mean(axis=0);axis/=np.linalg.norm(axis)
        clusters.append({'axis':axis,'support':int(mask.sum())})
        remaining=remaining[np.abs(remaining@axis)<config['orthogonality_abs_cos_max']]
    scored=[]
    for item in clusters:
        axis=item['axis'];proj=centers@axis;lo,hi=np.quantile(proj,[.02,.98]);extent=hi-lo
        support=np.abs(normal@axis)>=.8;lower=int(np.count_nonzero(support&(proj<=lo+.15)));upper=int(np.count_nonzero(support&(proj>=hi-.15)))
        extent_prior=np.exp(-.5*(np.log(max(extent,.1)/config['vertical_extent_target_m'])/config['vertical_extent_sigma_log'])**2)
        score=float(extent_prior*np.sqrt(max(1,min(lower,upper)))*np.log1p(item['support']))
        scored.append({'axis':axis,'score':score,'cluster_support':item['support'],'extent_m':float(extent),'lower':lower,'upper':upper})
    scored.sort(key=lambda r:r['score'],reverse=True)
    if not scored:return None,{'rejected':True,'reasons':['no_axis_cluster']}
    best=scored[0];runner=scored[1]['score'] if len(scored)>1 else 0;ratio=best['score']/max(runner,1e-9);sign_ratio=max(best['lower'],best['upper'])/max(1,min(best['lower'],best['upper']))
    reasons=[]
    if best['cluster_support']<config['minimum_cluster_support']:reasons.append('weak_normal_cluster')
    if ratio<config['minimum_axis_score_ratio']:reasons.append('axis_ambiguity')
    if sign_ratio<config['minimum_sign_support_ratio']:reasons.append('sign_ambiguity')
    up=best['axis'].copy()
    if best['lower']<best['upper']:up=-up
    cross=np.cross(up,[0.,0.,1.]);length=np.linalg.norm(cross);rot=Rotation.from_rotvec(cross/length*np.arccos(np.clip(up[2],-1,1))) if length>1e-10 else Rotation.identity()
    aligned=rot.apply(p).astype(np.float32)
    diag={'up_raw':up.tolist(),'axis_score_ratio':float(ratio),'sign_support_ratio':float(sign_ratio),'rejected':bool(reasons),'reject_reasons':reasons,'candidates':[{'score':r['score'],'cluster_support':r['cluster_support'],'extent_m':r['extent_m'],'lower':r['lower'],'upper':r['upper']} for r in scored]}
    return aligned,diag
