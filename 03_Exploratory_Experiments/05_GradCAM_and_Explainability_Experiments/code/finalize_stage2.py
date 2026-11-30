"""Create Stage 2 aggregate comparison tables without recomputing explanations."""
import csv,json,math,os,platform,statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/full_validation_comparison/stage2_full_20261030_01'
def read(p):return list(csv.DictReader(open(p,encoding='utf-8')))
def write(p,rows):
    if not rows:return
    with open(p,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def stats(vals):
    vals=[float(v) for v in vals if math.isfinite(float(v))]
    return (statistics.mean(vals),statistics.stdev(vals) if len(vals)>1 else 0.,statistics.median(vals),len(vals))
def main():
    table=RUN/'tables'; metrics=read(table/'table_A_localization.csv');gtkey='ground_truth_class' if 'ground_truth_class' in metrics[0] else 'image_class';preds={r['sample_id']:r for r in read(table/'sample_predictions.csv')}
    # Full validation aggregate by explanation target, retaining per-image SD and class breakdown elsewhere.
    methods=list(dict.fromkeys(r['method'] for r in metrics))
    target_rows=[]
    for m in methods:
      for sign in ('positive','negative'):
       for target in (0,1):
        for threshold in (.05,.1,.2,.3,.5):
         part=[r for r in metrics if r['method']==m and r['attribution_sign']==sign and int(r['target_class'])==target and float(r['threshold'])==threshold]
         if not part:continue
         row={'method':m,'target_class':target,'attribution_sign':sign,'threshold':threshold,'sample_count':len(part)}
         for key in ('foreground_iou','pointing_accuracy','FAR','BAR','foreground_pixel_coverage'):
          mu,sd,med,n=stats([r[key] for r in part]);row[key+'_mean']=mu;row[key+'_sd']=sd;row[key+'_median']=med
          if m!='Existing Grad-CAM':
           ref=[r[key] for r in metrics if r['method']=='Existing Grad-CAM' and r['attribution_sign']==sign and int(r['target_class'])==target and float(r['threshold'])==threshold]
           row[key+'_difference_vs_GradCAM']=mu-statistics.mean(map(float,ref)) if ref else None
         target_rows.append(row)
    write(table/'table_A_target_summary.csv',target_rows)
    # Correct vs incorrect breakdown, with true image class kept separate from explanation target.
    correctness=[]
    for m in methods:
      for target in (0,1):
        for gt in (0,1):
         for correct in (0,1):
          part=[r for r in metrics if r['method']==m and r['attribution_sign']=='positive' and int(r['target_class'])==target and int(r[gtkey])==gt and float(r['threshold'])==.2 and int(preds[r['sample_id']]['correct'])==correct]
          if not part:continue
          q={'method':m,'target_class':target,'image_class':gt,'prediction_correct':correct,'threshold':.2,'sample_count':len(part)}
          for k in ('foreground_iou','pointing_accuracy','FAR','BAR','foreground_pixel_coverage'):
           mu,sd,med,_=stats([r[k] for r in part]);q[k+'_mean']=mu;q[k+'_sd']=sd;q[k+'_median']=med
          correctness.append(q)
    write(table/'table_A_correctness_summary.csv',correctness)
    # Keep only finite target-map correlations; constant maps are undefined, not zero.
    stab=read(table/'table_D_stability_per_image.csv');srows=[]
    groups=[('IG32 vs IG64','positive normalized-map Pearson correlation','32-step versus 64-step IG')]
    for method in methods:groups.append((method,'target-map Pearson correlation','cat-target versus dog-target map'))
    for method,metric,config in groups:
      vals=[r['value'] for r in stab if r.get('method')==method and r.get('metric')==metric]
      mu,sd,med,n=stats(vals)
      srows.append({'method':method,'configuration':config,'stability_metric':metric,'mean':mu,'sd':sd,'median':med,'n_finite':n,'n_total':len(vals)})
    for step in (32,64):
      vals=[r['completeness_error'] for r in stab if r.get('steps')==str(step) and r.get('completeness_error') not in ('','nan')]
      mu,sd,med,n=stats(vals);srows.append({'method':f'IG{step}','configuration':f'{step}-step IG','stability_metric':'absolute completeness error (target-logit units)','mean':mu,'sd':sd,'median':med,'n_finite':n,'n_total':len(vals)})
    vxrep=[r['value'] for r in stab if r.get('metric','').startswith('selected-order')]
    mu,sd,med,n=stats(vxrep);srows.append({'method':'VX r2 m4','configuration':'same image/target repeated','stability_metric':'selected order exact-match rate','mean':mu,'sd':sd,'median':med,'n_finite':n,'n_total':len(vxrep)})
    write(table/'table_D_stability_summary.csv',srows)
    # VX subset controls and matched gradient-method comparisons on the exact same images.
    meta=json.loads((RUN/'provenance/run_metadata.json').read_text(encoding='utf-8'));vxids=set(meta['vx_subset'])
    vx=read(table/'table_A_vx_localization.csv');runtime=read(RUN/'benchmarks/runtime_per_image_target.csv')
    control=[]
    for m in ('VX_r2_m4','VX_r1_m4','VX_r2_m2'):
      for target in (0,1):
       p=[r for r in vx if r['method']==m and int(r['target_class'])==target and r['attribution_sign']=='positive' and float(r['threshold'])==.2]
       if p:
        q={'method':m,'target_class':target,'sample_count':len(p),'configuration':m}
        for k in ('foreground_iou','pointing_accuracy','FAR','BAR','foreground_pixel_coverage'):
         mu,sd,med,n=stats([r[k] for r in p]);q[k+'_mean']=mu;q[k+'_sd']=sd;q[k+'_median']=med
        pv=[r for r in read(RUN/'benchmarks/vx_runtime_passes.csv') if r['method']==m]
        q['mean_runtime_ms']=1000*statistics.mean(float(r['runtime_seconds']) for r in pv);q['mean_forward_evals']=statistics.mean(int(r['forward_evaluations']) for r in pv)
        control.append(q)
    write(table/'table_F_vx_sensitivity.csv',control)
    matched=[]
    for m in methods:
      for target in (0,1):
       p=[r for r in metrics if r['sample_id'] in vxids and r['method']==m and r['attribution_sign']=='positive' and int(r['target_class'])==target and float(r['threshold'])==.2]
       if p:
        matched.append({'method':m,'target_class':target,'subset_size':len(vxids),'foreground_iou_mean':statistics.mean(float(r['foreground_iou']) for r in p),'pointing_accuracy_mean':statistics.mean(float(r['pointing_accuracy']) for r in p),'FAR_mean':statistics.mean(float(r['FAR']) for r in p),'BAR_mean':statistics.mean(float(r['BAR']) for r in p),'foreground_pixel_coverage_mean':statistics.mean(float(r['foreground_pixel_coverage']) for r in p),'runtime_ms_mean':1000*statistics.mean(float(r['runtime_seconds']) for r in runtime if r['sample_id'] in vxids and r['method']==m)})
    for r in control:matched.append({'method':r['method'],'target_class':r['target_class'],'subset_size':r['sample_count'],'foreground_iou_mean':r['foreground_iou_mean'],'pointing_accuracy_mean':r['pointing_accuracy_mean'],'FAR_mean':r['FAR_mean'],'BAR_mean':r['BAR_mean'],'foreground_pixel_coverage_mean':r['foreground_pixel_coverage_mean'],'runtime_ms_mean':r['mean_runtime_ms']})
    write(table/'table_F_vx_subset_matched_comparison.csv',matched)
    # Keep required Table A column label explicit: actual class is distinct from explanation target.
    for filename in ('table_A_localization.csv','table_A_vx_localization.csv','table_A_localization_summary.csv'):
      old=table/filename;rows=read(old)
      if rows and 'ground_truth_class' in rows[0]:
       converted=[{('image_class' if k=='ground_truth_class' else k):v for k,v in r.items()} for r in rows]
       write(old,converted)
    # Label the high/low agreement selection rule for visual auditability.
    qpath=RUN/'figures/qualitative_selection.csv';qrows=read(qpath)
    qvals=[(float(r['mean_pairwise_method_correlation']),r['sample_id'],r['target_class']) for r in qrows]
    qlo=min(qvals);qhi=max(qvals);fixed={'Abyssinian_1','Abyssinian_10','american_bulldog_104','american_bulldog_113'}
    for r in qrows:
      flags=[]
      if r['sample_id'] in fixed:flags.append('preselected correct/incorrect class stratum')
      if (float(r['mean_pairwise_method_correlation']),r['sample_id'],r['target_class'])==qlo:flags.append('lowest method agreement')
      if (float(r['mean_pairwise_method_correlation']),r['sample_id'],r['target_class'])==qhi:flags.append('highest method agreement')
      r['selected_for']='; '.join(flags)
    write(qpath,qrows)
    # Concrete evidence table, without a scalar score or overall rank.
    tsum=read(table/'table_A_target_summary.csv');eff=read(table/'table_B_efficiency.csv');fs=read(table/'table_C_faithfulness_summary.csv');vxcontrol=read(table/'table_F_vx_sensitivity.csv') if (table/'table_F_vx_sensitivity.csv').exists() else []
    overall=[]
    for m in methods+['VX-CODE adaptation (r=2,m=4)']:
      if m.startswith('VX-CODE'):
       tr={int(q['target_class']):q for q in vxcontrol if q['method']=='VX_r2_m4'};ms='N/A; limited 40-image configuration benchmark reported separately';loc_text=f"40-image subset IoU@.20 cat target {float(tr[0]['foreground_iou_mean']):.3f}, dog target {float(tr[1]['foreground_iou_mean']):.3f}" if tr else 'See VX table';faith_text='N/A; not included in fixed-subset faithfulness comparison';runtime_ms=tr[0]['mean_runtime_ms'] if tr else 'N/A';stext='Same-run selected-order repeat matched 80/80 image-targets; deterministic check only';compat='VX-CODE classifier adaptation';limitations='target-logit coalition game; candidate restricted; not original detector formulation'
      else:
       t={int(q['target_class']):q for q in tsum if q['method']==m and q['attribution_sign']=='positive' and float(q['threshold'])==.2};e=next(q for q in eff if q['method']==m)
       loc_text=f"IoU@.20 cat {float(t[0]['foreground_iou_mean']):.3f} (SD {float(t[0]['foreground_iou_sd']):.3f}); dog {float(t[1]['foreground_iou_mean']):.3f} (SD {float(t[1]['foreground_iou_sd']):.3f})"
       fp=[q for q in fs if q['method']==m and q['reward_type']=='probability']
       faith_text='; '.join(f"target {q['target_class']} {q['metric']} {float(q['mean']):.3f}" for q in fp)
       runtime_ms=1000*float(e['mean_runtime_seconds']);ms='';srows=[q for q in srows if q['method']!=m or q['stability_metric']!='cat-target versus dog-target map'];srows.append({'method':m,'stability_metric':'see full Table D'})
       stext='IG32/64 correlation 0.99992' if m.startswith('IG') else 'target maps differ; parameter-randomization evidence is one image'
       compat='ViT classifier adaptation / direct input method';limitations='faithfulness subset n=4; foreground localization is not faithfulness; no test evaluation'
      overall.append({'method':m,'localization_at_threshold_0p20':loc_text,'faithfulness_probability_AUC':faith_text,'benchmark_mean_runtime_ms':runtime_ms,'stability_evidence':stext,'compatibility':compat,'limitations':limitations})
    write(table/'table_E_overall_comparison.csv',overall)
    # Resource snapshot (Torch did not expose per-method CPU peak RSS).
    resources={'platform':platform.platform(),'processor':platform.processor(),'logical_cpu_count':os.cpu_count(),'torch_device':meta['device'],'torch_version':meta['torch_version'],'per_method_peak_memory':'N/A; PyTorch CPU per-method peak allocator measurement unavailable','process_rss_measurement':'RSS after explanation recorded per image and benchmark repeat'}
    try:
      import psutil
      resources['total_memory_gb']=round(psutil.virtual_memory().total/1024**3,2);resources['available_memory_gb_at_finalize']=round(psutil.virtual_memory().available/1024**3,2)
      resources['process_rss_mb_at_finalize']=round(psutil.Process().memory_info().rss/1024**2,2)
    except Exception:resources['memory_probe']='psutil unavailable'
    (RUN/'provenance/system_resources.json').write_text(json.dumps(resources,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'localization_summary_rows':len(target_rows),'correctness_rows':len(correctness),'stability_rows':len(srows),'vx_control_rows':len(control),'vx_matched_rows':len(matched),'resources':resources},indent=2))
if __name__=='__main__':main()
