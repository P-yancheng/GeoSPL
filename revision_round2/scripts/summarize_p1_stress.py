from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
def boot(x):
    x=np.asarray(x);rng=np.random.default_rng(20261203);v=x[rng.integers(0,len(x),(10000,len(x)))].mean(axis=1);return float(np.quantile(v,.025)),float(np.quantile(v,.975))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    for phase in ['dev','holdout']:
        rows=list(csv.DictReader((out/'tables'/f'p1_stress_{phase}_per_scene.csv').open(encoding='utf-8')));summary=json.loads((out/'metrics'/f'p1_stress_{phase}_summary.json').read_text())
        clean={(r['scene_id'],r['mode']):float(r['miou']) for r in rows if r['perturbation']=='clean'}
        levels=sorted(set((r['perturbation'],r['level']) for r in rows if r['perturbation']!='clean'))
        output=[]
        for typ,level in levels:
            for mode in sorted(set(r['mode'] for r in rows)):
                rr=[r for r in rows if r['perturbation']==typ and r['level']==level and r['mode']==mode]
                scenes=sorted(set(r['scene_id'] for r in rr));seeds=sorted(set(int(r['seed']) for r in rr))
                scene_drop=[float(np.mean([float(r['miou']) for r in rr if r['scene_id']==sid]))-clean[sid,mode] for sid in scenes]
                ci=boot(scene_drop);agg=[summary[f'{typ}|{float(level)}|{seed}|{mode}']['miou_percent'] for seed in seeds]
                output.append({'perturbation':typ,'level':float(level),'mode':mode,'scene_count':len(scenes),'seed_count':len(seeds),'aggregate_miou_mean_of_seeds':float(np.mean(agg)),'aggregate_miou_sd_of_seeds':float(np.std(agg,ddof=1)),'mean_scene_change_from_clean_pp':float(np.mean(scene_drop)),'scene_change_ci95_low':ci[0],'scene_change_ci95_high':ci[1],'mean_seed_floor_iou':float(np.mean([summary[f'{typ}|{float(level)}|{seed}|{mode}']['per_class_iou_percent']['floor'] for seed in seeds])),'mean_seed_wall_iou':float(np.mean([summary[f'{typ}|{float(level)}|{seed}|{mode}']['per_class_iou_percent']['wall'] for seed in seeds])),'mean_seed_ceiling_iou':float(np.mean([summary[f'{typ}|{float(level)}|{seed}|{mode}']['per_class_iou_percent']['ceiling'] for seed in seeds])),'mean_seed_object_iou':float(np.mean([summary[f'{typ}|{float(level)}|{seed}|{mode}']['per_class_iou_percent']['object'] for seed in seeds]))})
        with (out/'tables'/f'p1_stress_{phase}_levels_summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
        print(phase,len(output),'level summaries')
if __name__=='__main__':main()
