from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from align_any_v2 import estimate_any_v2
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root))
    from utils.scannet_io import read_ply_vertices,read_axis_alignment
    cfg=json.loads((out/'configs/alignment_v2_dev_lock.json').read_text());ids=[s.strip() for s in (root/'data/scannet/splits/scannetv2_development15.txt').read_text().splitlines() if s.strip()];rows=[]
    for i,sid in enumerate(ids,1):
        d=root/'data/scannet/scans'/sid;v=read_ply_vertices(d/f'{sid}_vh_clean_2.ply');xyz=np.column_stack([v[k] for k in ('x','y','z')]).astype(np.float32);axis=read_axis_alignment(d/f'{sid}.txt');true_raw=axis[:3,:3].T@np.array([0.,0.,1.])
        for seed in [0]+cfg['rotation_seeds']:
            rot=Rotation.identity() if seed==0 else Rotation.random(random_state=np.random.default_rng(seed+int.from_bytes(hashlib.sha256(sid.encode()).digest()[:4],'little')))
            points=rot.apply(xyz).astype(np.float32);_,diag=estimate_any_v2(points,cfg)
            up=np.asarray(diag.get('up_raw',[np.nan]*3));truth=rot.as_matrix()@true_raw;angle=float(np.degrees(np.arccos(np.clip(up@truth,-1,1)))) if np.all(np.isfinite(up)) else float('nan')
            row={'scene_id':sid,'seed':seed,'rejected':diag['rejected'],'reason':';'.join(diag.get('reject_reasons',diag.get('reasons',[]))),'signed_angle_deg':angle,'axis_angle_deg':min(angle,180-angle) if np.isfinite(angle) else float('nan'),'axis_score_ratio':diag.get('axis_score_ratio'),'sign_support_ratio':diag.get('sign_support_ratio')};rows.append(row)
        print(i,len(ids),sid,'angles',[round(r['signed_angle_deg'],1) for r in rows[-4:]],flush=True)
    (out/'tables').mkdir(exist_ok=True)
    with (out/'tables/alignment_v2_dev_axis_only.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    accepted=[r for r in rows if not r['rejected']];coverage=len(accepted)/len(rows);median=float(np.median([r['signed_angle_deg'] for r in accepted])) if accepted else None;passed=coverage>=.8 and median is not None and median<=20
    summary={'case_count':len(rows),'accepted':len(accepted),'rejected':len(rows)-len(accepted),'coverage':coverage,'median_signed_error_deg_accepted':median,'median_axis_error_deg_accepted':float(np.median([r['axis_angle_deg'] for r in accepted])) if accepted else None,'dev_freeze_rule_passed':passed}
    (out/'metrics/alignment_v2_dev_axis_only_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(summary,flush=True)
if __name__=='__main__':main()
