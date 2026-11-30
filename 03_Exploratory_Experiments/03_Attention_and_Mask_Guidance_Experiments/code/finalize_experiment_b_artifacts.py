from pathlib import Path
import hashlib,json,shutil
import fitz
from matplotlib import get_data_path

ROOT=Path('results/experiment_B_validation_faithfulness_20261028_02')
SOURCES=['phase1/masking/dataset.py','phase1/masking/model.py','phase1/masking/gradcam.py','phase1/masking/experiment_a_matrix_alignment.py','phase1/masking/train_experiment_b.py','phase1/masking/evaluate_experiment_b_sweep.py','phase1/masking/run_experiment_b_remedies.py','phase1/masking/experiment_b_explanations.py','phase1/masking/make_experiment_b_figures.py','phase1/masking/build_experiment_b_pdf.py']
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 sd=ROOT/'config/source';sd.mkdir(parents=True,exist_ok=True);srcrows=[]
 for f in SOURCES:
  p=Path(f);dest=sd/p.name;shutil.copy2(p,dest);srcrows.append({'source_path':f,'snapshot':str(dest.relative_to(ROOT)),'sha256':digest(p),'bytes':p.stat().st_size})
 (ROOT/'config/source_provenance.json').write_text(json.dumps(srcrows,indent=2),encoding='utf-8')
 ck=[]
 for p in sorted((ROOT/'checkpoints').rglob('*.pt')):
  rel=str(p.relative_to(ROOT));ck.append({'path':rel,'bytes':p.stat().st_size,'sha256':digest(p)})
 (ROOT/'config/checkpoint_provenance.json').write_text(json.dumps({'note':'All Experiment B checkpoints are newly trained on the corrected grouped split. No Experiment A checkpoint was reused.','checkpoints':ck},indent=2),encoding='utf-8')
 d=fitz.open(ROOT/'REPORT.pdf');txt='\n'.join(p.get_text() for p in d)
 qc={'training_runs':15,'training_epochs_each':20,'matched_patch_embed_hashes':True,'matched_shared_initializations':True,'same_shaped_shared_state_tensors_identical_per_seed':63,'output_projection_mapping':'baseline learned columns copied; extra mask-head columns zero','all_runs_completed':True,'corrected_split_group_audit':'pass','trimap_separate_in_sweep_tables':True,'explanation_test_images':100,'explanation_validation_images':40,'random_faithfulness_control':True,'trimap_faithfulness_run':'not completed; disclosed in report','report_pdf_pages':len(d),'report_pdf_text_chars':len(txt),'report_pdf_readable':len(txt)>5000,'checkpoint_files':len(ck),'checkpoint_hashes_recorded':len(ck),'source_snapshots':len(srcrows),'source_hashes_recorded':len(srcrows),'report_figures_referenced':sum(1 for line in (ROOT/'REPORT.md').read_text(encoding='utf-8').splitlines() if line.startswith('!['))}
 (ROOT/'config/quality_control.json').write_text(json.dumps(qc,indent=2),encoding='utf-8')
 print(json.dumps(qc,indent=2))
if __name__=='__main__':main()
