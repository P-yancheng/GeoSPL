"""CPU voxel-adjacency region growing for raw XYZ points. No ScanNet segments used."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree

def region_ids(xyz:np.ndarray,voxel_m:float,normal_cos:float=.85):
    points=np.asarray(xyz,dtype=np.float32)
    if len(points)==0:raise ValueError('Empty point cloud')
    origin=points.min(axis=0)
    grid=np.floor((points-origin)/voxel_m).astype(np.int32)
    cells,inverse,counts=np.unique(grid,axis=0,return_inverse=True,return_counts=True)
    n=len(cells)
    centers=np.zeros((n,3),dtype=np.float64)
    for j in range(3):centers[:,j]=np.bincount(inverse,weights=points[:,j],minlength=n)/counts
    tree=cKDTree(centers)
    _,nbr=tree.query(centers,k=min(12,n))
    if nbr.ndim==1:nbr=nbr[:,None]
    local=centers[nbr];demean=local-local.mean(axis=1,keepdims=True)
    cov=np.einsum('nki,nkj->nij',demean,demean)
    _,vec=np.linalg.eigh(cov);normals=vec[:,:,0]
    index={tuple(row):i for i,row in enumerate(cells)}
    parent=np.arange(n,dtype=np.int32);rank=np.zeros(n,dtype=np.uint8)
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a=find(a);b=find(b)
        if a==b:return
        if rank[a]<rank[b]:a,b=b,a
        parent[b]=a
        if rank[a]==rank[b]:rank[a]+=1
    for i,row in enumerate(cells):
        for delta in ((1,0,0),(0,1,0),(0,0,1)):
            key=(int(row[0]+delta[0]),int(row[1]+delta[1]),int(row[2]+delta[2]))
            j=index.get(key)
            if j is not None and abs(float(normals[i]@normals[j]))>=normal_cos:union(i,j)
    roots=np.fromiter((find(i) for i in range(n)),dtype=np.int32,count=n)
    _,compact=np.unique(roots,return_inverse=True)
    return compact[inverse].astype(np.int32)
