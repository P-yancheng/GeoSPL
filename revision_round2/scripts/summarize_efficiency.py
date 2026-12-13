from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();rows=list(csv.DictReader((out/'tables/efficiency_round2_trials.csv').open(encoding='utf-8')))
    grouped={}
    for r in rows:grouped.setdefault((r['size_group'],r['scene_id'],r['method']),[]).append(r)
    scene=[]
    for (size,sid,method),rr in grouped.items():
        t=np.array([float(x['timed_seconds']) for x in rr]);m=np.array([float(x['peak_working_set_mb']) for x in rr])
        scene.append({'size_group':size,'scene_id':sid,'method':method,'point_count':int(rr[0]['point_count']),'repetitions':len(rr),'median_seconds':float(np.median(t)),'iqr_seconds':float(np.quantile(t,.75)-np.quantile(t,.25)),'std_seconds':float(np.std(t,ddof=1)),'median_peak_mb':float(np.median(m)),'max_peak_mb':float(np.max(m))})
    with (out/'tables/efficiency_round2_per_scene.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(scene[0]));w.writeheader();w.writerows(scene)
    overall=[]
    for size in ['small','medium','large']:
        for method in sorted(set(x['method'] for x in scene)):
            rr=[x for x in scene if x['size_group']==size and x['method']==method]
            overall.append({'size_group':size,'method':method,'scene_count':len(rr),'median_of_scene_medians_seconds':float(np.median([x['median_seconds'] for x in rr])),'median_scene_iqr_seconds':float(np.median([x['iqr_seconds'] for x in rr])),'median_process_peak_mb':float(np.median([x['median_peak_mb'] for x in rr])),'max_process_peak_mb':float(np.max([x['max_peak_mb'] for x in rr]))})
    with (out/'tables/efficiency_round2_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(overall[0]));w.writeheader();w.writerows(overall)
    print('EFFICIENCY',len(rows),'trials',len(scene),'scene-method summaries')
if __name__=='__main__':main()
