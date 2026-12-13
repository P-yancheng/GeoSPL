"""After predictions exist, use official axis and GT solely for diagnostics."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--phase',choices=['dev','holdout'],required=True);a=p.parse_args();root=a.root.resolve();out=a.out.resolve();sys.path.insert(0,str(root))
    from utils.scannet_io import read_ply_vertices,read_axis_alignment
    from utils.label_mapping import map_nyu40_to_four
    from route_a.common import confusion_matrix,metrics_from_confusion
    cfg=json.loads((out/'configs/alignment_lock.json').read_text());split='scannetv2_development15.txt' if a.phase=='dev' else 'scannetv2_final_holdout30.txt';ids=[s.strip() for s in (root/'data/scannet/splits'/split).read_text().splitlines() if s.strip()]
    rows=[];sums={}
    for sid in ids:
        d=root/'data/scannet/scans'/sid;lab=read_ply_vertices(d/f'{sid}_vh_clean_2.labels.ply');gt=map_nyu40_to_four(lab['label']);axis=read_axis_alignment(d/f'{sid}.txt');official_up=axis[:3,:3].T@np.array([0.,0.,1.])
        for seed in [0]+cfg['rotation_seeds']:
            for method in ['raw_z_prior','multi_axis']:
                file=out/'predictions/p1_align'/a.phase/method/f'{sid}_seed{seed}.npz';meta=json.loads(file.with_suffix('.json').read_text());true_up=np.asarray(meta['rotation_matrix'])@official_up;diag=meta['diagnostics'];up=np.asarray(diag.get('up_raw',[np.nan]*3));cos=np.clip(float(up@true_up),-1,1);ang=float(np.degrees(np.arccos(cos))) if np.all(np.isfinite(up)) else float('nan');axis_ang=min(ang,180-ang) if np.isfinite(ang) else float('nan')
                key=(method,seed);sums.setdefault(key,{'cm':np.zeros((4,4),np.int64),'accepted':0,'rejected':0})
                row={'scene_id':sid,'phase':a.phase,'method':method,'seed':seed,'applied_rotation_deg':float(np.degrees(Rotation.from_matrix(np.asarray(meta['rotation_matrix'])).magnitude())),'rejected':meta['rejected'],'reject_reasons':';'.join(meta['reasons']),'angle_deg':ang,'axis_angle_deg':axis_ang,'seconds':meta['seconds'],'axis_score_ratio':diag.get('axis_score_ratio'),'sign_support_ratio':diag.get('sign_support_ratio'),'miou':None,'oa':None}
                if meta['rejected']:
                    sums[key]['rejected']+=1
                else:
                    with np.load(file) as z:pred=z['labels']
                    cm=confusion_matrix(gt,pred);m=metrics_from_confusion(cm);sums[key]['cm']+=cm;sums[key]['accepted']+=1;row['miou']=m['miou_percent'];row['oa']=m['overall_accuracy_percent']
                    for cls,val in m['per_class_iou_percent'].items():row[cls+'_iou']=val
                    dest=out/'metrics/p1_alignment'/a.phase/method/f'{sid}_seed{seed}.json';dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps({'row':row,'confusion':cm.tolist()},indent=2),encoding='utf-8')
                rows.append(row)
    (out/'tables').mkdir(exist_ok=True)
    fields=sorted({k for row in rows for k in row})
    with (out/'tables'/f'p1_alignment_{a.phase}_per_scene.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    summary={}
    for (method,seed),x in sums.items():
        rr=[r for r in rows if r['method']==method and r['seed']==seed and not r['rejected']]
        summary[f'{method}_seed{seed}']={'accepted':x['accepted'],'rejected':x['rejected'],'conditional_metrics':metrics_from_confusion(x['cm']) if x['accepted'] else None,'median_angle_deg':float(np.nanmedian([r['angle_deg'] for r in rr])) if rr else None,'median_axis_angle_deg':float(np.nanmedian([r['axis_angle_deg'] for r in rr])) if rr else None}
    (out/'metrics'/f'p1_alignment_{a.phase}_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('ALIGN EVAL',a.phase,{k:(v['accepted'],v['rejected'],round(v['median_angle_deg'],2) if v['median_angle_deg'] is not None else None) for k,v in summary.items()},flush=True)
if __name__=='__main__':main()
