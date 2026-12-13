from __future__ import annotations
import argparse,csv,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root))
    from utils.scannet_io import read_ply_vertices
    ids=[s.strip() for s in (root/'data/scannet/splits/scannetv2_development15.txt').read_text().splitlines() if s.strip()];rows=[]
    for sid in ids:
        v=read_ply_vertices(root/'data/scannet/scans'/sid/f'{sid}_vh_clean_2.ply');xyz=np.column_stack([v[k] for k in ('x','y','z')]);rng=np.random.default_rng(2026);sample=xyz[rng.choice(len(xyz),min(10000,len(xyz)),replace=False)];dist,_=cKDTree(xyz).query(sample,k=2)
        rows.append({'scene_id':sid,'point_count':len(xyz),'median_nearest_neighbor_m':float(np.median(dist[:,1])),'p90_nearest_neighbor_m':float(np.quantile(dist[:,1],.9)),'x_extent_m':float(np.ptp(xyz[:,0])),'y_extent_m':float(np.ptp(xyz[:,1])),'z_extent_m':float(np.ptp(xyz[:,2]))})
    (out/'tables').mkdir(exist_ok=True)
    with (out/'tables/dev15_noise_scale_audit.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('median spacing m',np.median([r['median_nearest_neighbor_m'] for r in rows]),'median z extent m',np.median([r['z_extent_m'] for r in rows]))
if __name__=='__main__':main()
