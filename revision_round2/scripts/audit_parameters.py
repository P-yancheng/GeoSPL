from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=a.out.resolve()
    source=root/'configs/best_v2_parameters.json';params=json.loads(source.read_text())['best_parameters'];old=json.loads((root/'revision_cpu/metrics/exp02_03_summary.json').read_text())
    units={'normal_k':'neighbors','histogram_bin':'m','floor_offset':'m','floor_normal_min':'|normal_z| cosine','ceiling_offset':'m','ceiling_normal_min':'|normal_z| cosine','wall_normal_max':'|normal_z| cosine','wall_boundary_distance':'m','wall_vertical_span':'m'}
    rows=[];invalid=[]
    for key,value in params.items():
        low=max(4,int(round(value*.8))) if key=='normal_k' else value*.8
        high=max(4,int(round(value*1.2))) if key=='normal_k' else value*1.2
        ok=all(0<=x<=1 for x in (low,value,high)) if key in ('floor_normal_min','ceiling_normal_min','wall_normal_max') else all(x>0 for x in (low,value,high))
        if not ok:invalid.append(key)
        for level,v in [('low',low),('mid',value),('high',high)]:
            result=old['B_Robust'] if level=='mid' else old.get(key+'_'+level)
            rows.append({'parameter':key,'level':level,'actual_value':v,'unit':units[key],'valid_range':ok,'historic_result_exists':result is not None,'historic_holdout_miou':result['miou_percent'] if result else None})
    out.joinpath('tables').mkdir(exist_ok=True)
    with (out/'tables/parameter_actual_values.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={'frozen_config_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'parameter_count':len(params),'variant_count':len(rows)-len(params),'invalid_parameters':invalid,'missing_historic_results':[r for r in rows if not r['historic_result_exists']]}
    out.joinpath('metrics/parameter_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
if __name__=='__main__':main()
