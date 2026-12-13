"""Estimate vertical axis from raw XYZ geometry, without ScanNet axis metadata."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

def estimate_up(xyz:np.ndarray):
    points=np.asarray(xyz,dtype=np.float64)
    if len(points)<100:raise ValueError('Need at least 100 raw points')
    # Voxel centers limit memory. Raw scanner Z is a weak orientation prior,
    # while the plane-normal statistics determine the final tilt correction.
    grid=np.floor((points-points.min(axis=0))/.10).astype(np.int32)
    cells,inv,count=np.unique(grid,axis=0,return_inverse=True,return_counts=True)
    centers=np.column_stack([np.bincount(inv,weights=points[:,j])/count for j in range(3)])
    if len(centers)>40000:centers=centers[np.linspace(0,len(centers)-1,40000,dtype=int)]
    tree=cKDTree(centers);_,neighbors=tree.query(centers,k=min(16,len(centers)))
    if neighbors.ndim==1:neighbors=neighbors[:,None]
    local=centers[neighbors];local=local-local.mean(axis=1,keepdims=True)
    cov=np.einsum('nki,nkj->nij',local,local)
    eigen,vec=np.linalg.eigh(cov);normals=vec[:,:,0]
    flatness=np.divide(eigen[:,1],np.maximum(eigen[:,2],1e-9))
    horiz=(np.abs(normals[:,2])>.65)&(flatness<.3)
    if horiz.sum()<50:
        # Wall-heavy fallback: orientation tensor plus proximity to raw scanner Z.
        tensor=normals.T@normals
        _,axes=np.linalg.eigh(tensor)
        up=axes[:,np.argmax(np.abs(axes[2]))]
        source='wall_fallback'
    else:
        chosen=normals[horiz].copy();chosen[chosen[:,2]<0]*=-1
        tensor=chosen.T@chosen
        _,axes=np.linalg.eigh(tensor);up=axes[:,-1]
        source='horizontal_planes'
    if up[2]<0:up=-up
    up=up/np.linalg.norm(up)
    if abs(float(up[2]))<.6:raise ValueError('Vertical direction ambiguous')
    # Compare low/high horizontal support to diagnose the floor/ceiling sign.
    projection=centers@up;low=np.quantile(projection,.05);high=np.quantile(projection,.95)
    support_low=int(((projection<low+.12)&(np.abs(normals@up)>.8)).sum())
    support_high=int(((projection>high-.12)&(np.abs(normals@up)>.8)).sum())
    target=np.array([0.,0.,1.])
    axis=np.cross(up,target);norm=np.linalg.norm(axis)
    rot=Rotation.from_rotvec(axis/norm*np.arccos(np.clip(up@target,-1,1))) if norm>1e-10 else Rotation.identity()
    aligned=rot.apply(points).astype(np.float32)
    return aligned,{'up_raw':up.tolist(),'source':source,'horizontal_candidate_count':int(horiz.sum()),'low_support':support_low,'high_support':support_high,'orientation_assumption':'raw scanner positive Z is up'}
