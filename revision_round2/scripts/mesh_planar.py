"""Experimental mesh-edge planar regions. This is not ScanNet Segmentator."""
from __future__ import annotations
import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def mesh_regions(mesh_path, tile_m=.30, normal_cos=.95, plane_offset_m=.03, rgb_distance_max=None, region_plane_max_m=None):
    mesh=o3d.io.read_triangle_mesh(str(mesh_path),enable_post_processing=False)
    xyz=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles,dtype=np.int32)
    if len(xyz)==0 or len(faces)==0:raise ValueError('Empty mesh or no triangles')
    if faces.min()<0 or faces.max()>=len(xyz):raise ValueError('Triangle index out of bounds')
    mesh.compute_vertex_normals();normal=np.asarray(mesh.vertex_normals)
    normal=np.nan_to_num(normal);norm=np.linalg.norm(normal,axis=1);normal=np.divide(normal,norm[:,None],out=np.zeros_like(normal),where=norm[:,None]>1e-9)
    edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]],axis=0)
    i,j=edges[:,0],edges[:,1]
    # XY tiles bound horizontal region extent while allowing vertical wall span.
    tile=np.floor((xyz[:,:2]-xyz[:,:2].min(axis=0))/tile_m).astype(np.int32)
    good=np.all(tile[i]==tile[j],axis=1)
    good&=(np.abs(np.einsum('ij,ij->i',normal[i],normal[j]))>=normal_cos)
    edge_delta=xyz[j]-xyz[i]
    good&=(np.abs(np.einsum('ij,ij->i',normal[i],edge_delta))<=plane_offset_m)
    good&=(np.abs(np.einsum('ij,ij->i',normal[j],edge_delta))<=plane_offset_m)
    # Only the color-assisted variant gates edges by normalized RGB distance.
    # This affects region formation before classification. The original ScanNet
    # pipeline instead uses the provided segment IDs and never calls this step.
    if rgb_distance_max is not None:
        color=np.asarray(mesh.vertex_colors)
        if len(color)!=len(xyz):raise ValueError('Mesh RGB missing')
        good&=(np.linalg.norm(color[i]-color[j],axis=1)<=rgb_distance_max)
    # Add the retained undirected edges in both directions. The full vertex
    # count fixes the matrix shape, so isolated vertices get their own labels.
    i=i[good];j=j[good]
    graph=coo_matrix((np.ones(2*len(i),dtype=np.uint8),(np.concatenate([i,j]),np.concatenate([j,i]))),shape=(len(xyz),len(xyz))).tocsr()
    n,labels=connected_components(graph,directed=False,return_labels=True)
    if region_plane_max_m is not None:
        # Split components whose point-to-best-plane residual exceeds a fixed limit.
        # Every outlier remains assigned; this is a diagnostic planar consistency gate.
        order=np.argsort(labels,kind='stable');sorted_labels=labels[order];bounds=np.r_[0,np.flatnonzero(np.diff(sorted_labels))+1,len(labels)]
        next_id=n
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            ids=order[lo:hi]
            if len(ids)<30:continue
            p=xyz[ids];center=p.mean(axis=0);cov=(p-center).T@(p-center);_,basis=np.linalg.eigh(cov);residual=(p-center)@basis[:,0]
            if np.quantile(np.abs(residual),.9)<=region_plane_max_m:continue
            bins=np.floor(residual/region_plane_max_m).astype(np.int32);unique,inv=np.unique(bins,return_inverse=True)
            if len(unique)>1:
                labels[ids]=next_id+inv;next_id+=len(unique)
        # A residual bin can occur in disconnected parts of the parent region.
        # Recompute mesh-edge connectivity within each bin so every final ID
        # denotes one connected region. This fixes the recorded v1 failure.
        same=labels[edges[:,0]]==labels[edges[:,1]]
        a=edges[same,0];b=edges[same,1]
        graph=coo_matrix((np.ones(2*len(a),dtype=np.uint8),(np.concatenate([a,b]),np.concatenate([b,a]))),shape=(len(xyz),len(xyz))).tocsr()
        _,labels=connected_components(graph,directed=False,return_labels=True)
    return labels.astype(np.int32),{'vertex_count':int(len(xyz)),'face_count':int(len(faces)),'edge_count':int(len(edges)),'retained_edges':int(len(i)),'region_count':int(len(np.unique(labels))),'algorithm':'experimental_mesh_planar_tiles'}
