from __future__ import annotations
from pathlib import Path
import re,textwrap
import fitz
from PIL import Image
ROOT=Path('results/experiment_A_complete_comparison_20261028_1430')
OUT=ROOT/'REPORT.pdf'
FONT='C:/Windows/Fonts/arial.ttf';BOLD='C:/Windows/Fonts/arialbd.ttf'
PAGE_W,PAGE_H=612,792

def clean(s):
 s=s.replace('✓','OK').replace('✗','ERR').replace('×','x').replace('−','-').replace('±','+/-').replace('λ','lambda').replace('Δ','Delta').replace('ᶫ','l').replace('ᵢ','i').replace('ⱼ','j').replace('ʰ','h').replace('ε','eps').replace('→','->').replace('≤','<=').replace('≥','>=')
 s=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'\1 [\2]',s)
 s=s.replace('**','').replace('`','').replace('\\','')
 return s

def main():
 doc=fitz.open();doc.set_metadata({'title':'Complete Experiment A - Attention-Matrix Alignment','author':'B.Tech research project','subject':'Full lambda sweep, localization and Grad-CAM results'})
 page=doc.new_page(width=PAGE_W,height=PAGE_H);page.insert_font(fontname='Arial',fontfile=FONT);page.insert_font(fontname='ArialB',fontfile=BOLD)
 page.draw_rect(fitz.Rect(0,0,PAGE_W,12),color=None,fill=(.15,.32,.48));page.insert_text((48,92),'Complete Experiment A',fontname='ArialB',fontsize=26,color=(.12,.22,.33));page.insert_text((48,126),'Attention-Matrix Alignment | Full Comparisons and Explanations',fontname='Arial',fontsize=13,color=(.25,.32,.4));page.insert_text((48,160),'Oxford-IIIT Pets | Cat vs Dog | Seed-42 fixed split',fontname='Arial',fontsize=10,color=(.25,.32,.4))
 summary='Full comparison of the ordinary D2 reference and the existing two-learned-head plus fixed-mask-head model for lambda 0, 0.05, 0.10, and 0.20. Both uniform and ground-truth trimap inference are evaluated. The trimap condition is an oracle diagnostic.'
 page.insert_textbox(fitz.Rect(48,195,560,276),summary,fontname='Arial',fontsize=12,lineheight=1.5,color=(.12,.12,.12))
 chart=ROOT/'figures/classification_comparisons/classification_all_lambda.png'
 if chart.exists():page.insert_image(fitz.Rect(50,300,562,510),filename=str(chart),keep_proportion=True)
 page.insert_textbox(fitz.Rect(48,545,555,705),'Reference test accuracy / macro-F1: 0.719 / 0.631. Masked + Uniform remains below the reference in both metrics for every lambda; learned-attention IoU improves modestly. Trimap results are privileged because the fixed head receives ground-truth foreground occupancy. See the Markdown report for the complete tables, methods, checkpoints, per-image predictions and limitations.',fontname='Arial',fontsize=11,lineheight=1.4,color=(.12,.12,.12))
 # Flow the report text. Tables remain as readable compact rows; page headers/footers are added after.
 text=(ROOT/'REPORT.md').read_text(encoding='utf-8').splitlines();y=48;page.insert_font(fontname='Arial',fontfile=FONT);page.insert_font(fontname='ArialB',fontfile=BOLD)
 def newpage():
  nonlocal page,y
  page=doc.new_page(width=PAGE_W,height=PAGE_H);page.insert_font(fontname='Arial',fontfile=FONT);page.insert_font(fontname='ArialB',fontfile=BOLD);y=48
 newpage()  # keep the title page separate from the flowing report
 for raw in text:
  line=raw.strip()
  if not line: y+=5;continue
  if line.startswith('!['):continue
  if line.startswith('|---'):continue
  if line.startswith('|'):
   line='  '.join(c.strip() for c in line.strip('|').split('|'))
  level=0
  if line.startswith('# '):level=1;line=line[2:]
  elif line.startswith('## '):level=2;line=line[3:]
  elif line.startswith('### '):level=3;line=line[4:]
  line=clean(line)
  if line.startswith('- '):line='• '+line[2:]
  fs={1:18,2:13,3:11}.get(level,8.5 if raw.startswith('|') else 9.2)
  lh=fs*1.35
  maxchars=120 if raw.startswith('|') else (100 if fs<=9.2 else 68)
  wrapped=textwrap.wrap(line,width=maxchars,break_long_words=True,break_on_hyphens=False) or ['']
  need=len(wrapped)*lh+(8 if level else 2)
  if y+need>PAGE_H-48:newpage()
  for w in wrapped:
   page.insert_text((48,y+fs),w,fontname='ArialB' if level else 'Arial',fontsize=fs,color=(.12,.2,.3) if level else (.1,.1,.1));y+=lh
  y+=7 if level else 2
 # Figure appendix pages in the same organization as the reference packet.
 groups=[('Attention maps','figures/attention_maps'),('Checkpoint progression - post-attention Grad-CAM','figures/checkpoint_progression_gradcam'),('Explanation heatmaps','figures/explanation_heatmaps'),('Explanation overlays','figures/explanation_overlays'),('Grad-CAM comparisons','figures/gradcam'),('Aggregate classification, localization, confusion and histories','figures')]
 for title,rel in groups:
  pdir=ROOT/rel
  files=sorted(pdir.glob('*.png')) if title!='Aggregate classification, localization, confusion and histories' else [ROOT/'figures/classification_comparisons/classification_all_lambda.png',ROOT/'figures/localization_comparisons/localization_all_lambda.png',ROOT/'figures/confusion_matrices/confusion_matrices_all_conditions.png',ROOT/'figures/training_histories/training_histories.png']
  for image in files:
   if not image.exists():continue
   p=doc.new_page(width=PAGE_W,height=PAGE_H);p.insert_font(fontname='Arial',fontfile=FONT);p.insert_font(fontname='ArialB',fontfile=BOLD);p.insert_text((38,28),title+' | '+image.stem.replace('_',' '),fontname='ArialB',fontsize=10,color=(.14,.25,.36));small=Image.open(image).convert('RGB');small.thumbnail((1700,2100));jpg=ROOT/'config'/'pdf_images'/f'{image.parent.name}_{image.stem}.jpg';jpg.parent.mkdir(parents=True,exist_ok=True);small.save(jpg,format='JPEG',quality=90,optimize=True);p.insert_image(fitz.Rect(24,42,588,772),filename=str(jpg),keep_proportion=True)
 # page numbers, light footer
 for i,p in enumerate(doc):
  if i==0:continue
  p.insert_text((48,780),f'Experiment A complete comparison | {i+1} / {len(doc)}',fontname='Arial',fontsize=7,color=(.4,.4,.4))
 doc.save(OUT,garbage=4,deflate=True)
 print(f'{OUT.resolve()} | {len(doc)} pages | {OUT.stat().st_size} bytes')
if __name__=='__main__':main()

