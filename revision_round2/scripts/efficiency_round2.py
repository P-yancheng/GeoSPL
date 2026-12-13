from __future__ import annotations
import argparse,csv,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np,psutil

def one(root,out,sid,method,rep):
    # Peak working set is a Windows metric. An unavailable value is not zero memory.
    if sys.platform != "win32":
        raise SystemExit("Use Windows for the locked working-set benchmark; use tools/benchmark_route_a_cost.py for the separate Linux experiment.")
    cfg=json.loads((out/'configs/efficiency_lock.json').read_text());proc=psutil.Process()
    available=proc.cpu_affinity();affinity=available[:cfg['threads']];proc.cpu_affinity(affinity)
    sys.path.insert(0,str(root));sys.path.insert(0,str(root/'revision_cpu/scripts'));sys.path.insert(0,str(out/'scripts'))
    from utils.scannet_io import read_ply_vertices,read_axis_alignment
    from utils.pseudo_label_v2 import apply_axis_alignment,load_seg_indices,generate_v2_pseudo_labels
    from utils.pseudo_label_baseline import generate_legacy_pseudo_labels
    from route_a.methods import load_frozen_geospl_parameters,generate_ransac_context_labels,ransac_parameters_from_mapping
    from route_a.common import deterministic_scene_seed
    from align_raw import estimate_up
    from mesh_planar import mesh_regions
    from exp01_public_plane import predict as published_predict
    sel=json.loads((out/'configs/p0_dev_selection.json').read_text())['selected_candidate'];segcfg=next(c for c in json.loads((out/'configs/p0_candidate_lock.json').read_text())['candidates'] if c['id']==sel)
    d=root/'data/scannet/scans'/sid;mesh_path=d/f'{sid}_vh_clean_2.ply';v=read_ply_vertices(mesh_path);xyz=np.column_stack([v[k] for k in ('x','y','z')]).astype(np.float32)
    pars=load_frozen_geospl_parameters(root/'configs/best_v2_parameters.json')
    def run():
        if method=='GeoSPL_autonomous_round2':
            aligned,_=estimate_up(xyz);seg,_=mesh_regions(mesh_path,tile_m=segcfg['tile_m'],normal_cos=segcfg['normal_cos'],plane_offset_m=segcfg['plane_offset_m'],rgb_distance_max=segcfg.get('rgb_distance_max'),region_plane_max_m=segcfg.get('region_plane_max_m'));return generate_v2_pseudo_labels(aligned,seg,None,pars)
        axis=read_axis_alignment(d/f'{sid}.txt');aligned=apply_axis_alignment(xyz,axis)
        if method=='FRG':return generate_legacy_pseudo_labels(aligned)
        if method=='RANSAC_Context':
            conf=json.loads((root/'configs/route_a_evidence_v1.json').read_text());rp=ransac_parameters_from_mapping(conf['ransac_context_parameters']);return generate_ransac_context_labels(aligned,rp,seed=deterministic_scene_seed(rp.random_seed,sid))
        if method=='GeoSPL_official':return generate_v2_pseudo_labels(xyz,load_seg_indices(d,sid),axis,pars)
        if method=='Published_plane_adaptation':return published_predict(aligned)
        raise ValueError(method)
    run();t=time.perf_counter();run();elapsed=time.perf_counter()-t;mem=proc.memory_info()
    row={'scene_id':sid,'method':method,'repetition':rep,'point_count':len(xyz),'timed_seconds':elapsed,'peak_working_set_mb':getattr(mem,'peak_wset',0)/1e6,'rss_after_mb':mem.rss/1e6,'os_thread_count_after':proc.num_threads(),'configured_threads':cfg['threads'],'cpu_affinity':str(affinity),'warmup_count':1,'input_vertex_load_in_timing':False,'input_vertex_load_in_memory':True}
    f=out/'metrics/efficiency'/f'{sid}_{method}_rep{rep}.json';f.parent.mkdir(parents=True,exist_ok=True);f.write_text(json.dumps(row,indent=2),encoding='utf-8');print(sid,method,rep,round(elapsed,3),round(row['peak_working_set_mb'],1),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scene');p.add_argument('--method');p.add_argument('--rep',type=int);a=p.parse_args();root=a.root.resolve();out=a.out.resolve();cfg=json.loads((out/'configs/efficiency_lock.json').read_text())
    if a.scene:return one(root,out,a.scene,a.method,a.rep)
    env=os.environ.copy()
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]=str(cfg['threads'])
    rows=[]
    for size,ids in cfg['scenes'].items():
        for sid in ids:
            for method in cfg['methods']:
                for rep in range(1,cfg['repetitions']+1):
                    file=out/'metrics/efficiency'/f'{sid}_{method}_rep{rep}.json'
                    if not file.exists():
                        if psutil.disk_usage(str(out)).free<5*(2**30):raise RuntimeError('Output volume has less than 5 GiB free')
                        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--root',str(root),'--out',str(out),'--scene',sid,'--method',method,'--rep',str(rep)],env=env,check=True)
                    row=json.loads(file.read_text());row['size_group']=size;rows.append(row)
    (out/'tables').mkdir(exist_ok=True)
    with (out/'tables/efficiency_round2_trials.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
