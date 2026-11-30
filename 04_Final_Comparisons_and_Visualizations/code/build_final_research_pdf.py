"""Render the final research Markdown, plots and qualitative panels into a PDF."""
from pathlib import Path
import csv,re,html,json,math
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER,TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate,Paragraph,Spacer,PageBreak,Image as RLImage,
 Table,TableStyle,KeepTogether)

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"results/next_research_phase"
REPORT=BASE/"reports/complete_research_report.md"
PDF=BASE/"reports/final_six_model_comparison.pdf"
PAGE_W,PAGE_H=A4
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="ReportTitle",parent=styles["Title"],fontName="Helvetica-Bold",fontSize=21,leading=25,textColor=colors.HexColor("#16324f"),spaceAfter=12,alignment=TA_LEFT))
styles.add(ParagraphStyle(name="ReportH2",parent=styles["Heading1"],fontName="Helvetica-Bold",fontSize=15,leading=19,textColor=colors.HexColor("#16324f"),spaceBefore=12,spaceAfter=7,keepWithNext=True))
styles.add(ParagraphStyle(name="ReportH3",parent=styles["Heading2"],fontName="Helvetica-Bold",fontSize=11.5,leading=14,textColor=colors.HexColor("#276678"),spaceBefore=8,spaceAfter=5,keepWithNext=True))
styles.add(ParagraphStyle(name="ReportBody",parent=styles["BodyText"],fontName="Helvetica",fontSize=8.7,leading=12.2,spaceAfter=6))
styles.add(ParagraphStyle(name="ReportBullet",parent=styles["BodyText"],fontName="Helvetica",fontSize=8.5,leading=11.3,leftIndent=12,firstLineIndent=-8,spaceAfter=3))
styles.add(ParagraphStyle(name="SmallCaption",parent=styles["BodyText"],fontName="Helvetica-Oblique",fontSize=7.5,leading=9,textColor=colors.HexColor("#44546a"),alignment=TA_CENTER,spaceAfter=8))
styles.add(ParagraphStyle(name="TableCell",parent=styles["BodyText"],fontName="Helvetica",fontSize=6.3,leading=7.6,spaceAfter=0))
styles.add(ParagraphStyle(name="TableHead",parent=styles["BodyText"],fontName="Helvetica-Bold",fontSize=6.5,leading=7.8,textColor=colors.white,spaceAfter=0))

def inline(s):
    s=html.escape(s,quote=False)
    s=re.sub(r"\[([^\]]+)\]\(([^)]+)\)",r'<link href="\2" color="#1f6e8c">\1</link>',s)
    s=re.sub(r"\*\*(.+?)\*\*",r"<b>\1</b>",s)
    s=re.sub(r"`([^`]+)`",r'<font name="Courier">\1</font>',s)
    return s

def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def md_table(lines,doc_width):
    rows=[]
    for ln in lines:
        vals=[x.strip() for x in ln.strip().strip("|").split("|")]
        if vals and all(re.fullmatch(r":?-{3,}:?",v.replace(" ","")) for v in vals):continue
        rows.append(vals)
    if not rows:return Spacer(1,1)
    n=max(map(len,rows));rows=[r+[""]*(n-len(r)) for r in rows]
    font=6.1 if n>=8 else 6.7
    cell=ParagraphStyle("cell",parent=styles["TableCell"],fontSize=font,leading=font+1.2)
    head=ParagraphStyle("head",parent=styles["TableHead"],fontSize=font,leading=font+1.2)
    data=[[Paragraph(inline(v),head if i==0 else cell) for v in row] for i,row in enumerate(rows)]
    first=min(150,doc_width*.28);rem=(doc_width-first)/(n-1) if n>1 else doc_width
    widths=[first]+[rem]*(n-1) if n>1 else [doc_width]
    t=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT",splitByRow=1)
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#214e6b")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f1f5f8")]),
        ("GRID",(0,0),(-1,-1),.25,colors.HexColor("#bcc9d3")),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),4),
        ("RIGHTPADDING",(0,0),(-1,-1),4),("TOPPADDING",(0,0),(-1,-1),4),
        ("BOTTOMPADDING",(0,0),(-1,-1),4)]))
    return t

def image_flow(path,doc_width,max_height=6.0*inch):
    p=Path(path)
    if not p.is_absolute():p=(REPORT.parent/p).resolve()
    if not p.exists():return Paragraph(f"[Figure unavailable: {html.escape(str(p.name))}]",styles["SmallCaption"])
    im=RLImage(str(p),width=doc_width,height=max_height,kind="proportional")
    return im

def page_decor(canvas,doc):
    canvas.saveState()
    if doc.page>1:
        canvas.setStrokeColor(colors.HexColor("#d4dde5"));canvas.line(doc.leftMargin,PAGE_H-.48*inch,PAGE_W-doc.rightMargin,PAGE_H-.48*inch)
        canvas.setFont("Helvetica",7);canvas.setFillColor(colors.HexColor("#536878"))
        canvas.drawString(doc.leftMargin,PAGE_H-.38*inch,"NEXT RESEARCH PHASE | OXFORD-IIIT PETS")
        canvas.drawRightString(PAGE_W-doc.rightMargin,.35*inch,str(doc.page))
    canvas.restoreState()

doc=SimpleDocTemplate(str(PDF),pagesize=A4,rightMargin=.55*inch,leftMargin=.55*inch,topMargin=.68*inch,bottomMargin=.58*inch,title="Mask-guided Vision Transformers research comparison",author="Research phase report")
story=[];lines=REPORT.read_text(encoding="utf-8").splitlines();i=0
while i<len(lines):
    line=lines[i].rstrip()
    if not line or line=="---":i+=1;continue
    if line.startswith("!["):
        m=re.match(r"!\[([^\]]*)\]\(([^)]+)\)",line)
        if m:
            story.append(Spacer(1,5));story.append(image_flow(m.group(2),doc.width,5.8*inch));story.append(Paragraph(inline(m.group(1)),styles["SmallCaption"]))
        i+=1;continue
    if line.startswith("|"):
        block=[]
        while i<len(lines) and lines[i].strip().startswith("|"):block.append(lines[i]);i+=1
        story.append(Spacer(1,4));story.append(md_table(block,doc.width));story.append(Spacer(1,6));continue
    m=re.match(r"^(#{1,3})\s+(.*)$",line)
    if m:
        level=len(m.group(1));text=inline(m.group(2))
        style=styles["ReportTitle"] if level==1 else styles["ReportH2"] if level==2 else styles["ReportH3"]
        story.append(Paragraph(text,style));i+=1;continue
    if line.startswith("- "):
        story.append(Paragraph("<bullet>&bull;</bullet> "+inline(line[2:]),styles["ReportBullet"]));i+=1;continue
    # Join wrapped Markdown paragraph lines until the next block.
    para=[line];i+=1
    while i<len(lines) and lines[i].strip() and lines[i].strip()!="---" and not lines[i].lstrip().startswith(("#","|","![","- ")):
        para.append(lines[i].strip());i+=1
    story.append(Paragraph(inline(" ".join(para)),styles["ReportBody"]))

# Detailed supporting result tables referenced in the report.
story.extend([PageBreak(),Paragraph("Detailed result tables",styles["ReportH2"]),Paragraph("Full classification metrics by class",styles["ReportH3"])])
metrics=read_csv(BASE/"evaluation/classification/test_metrics.csv")
rows=[["Model","Cat precision / recall / F1","Dog precision / recall / F1","Balanced acc.","PR-AUC","Brier","ECE"]]
for r in metrics:rows.append([r["model"]," / ".join(f"{float(r[k]):.3f}" for k in ("cat_precision","cat_recall","cat_f1"))," / ".join(f"{float(r[k]):.3f}" for k in ("dog_precision","dog_recall","dog_f1")),f"{float(r['balanced_accuracy']):.3f}",f"{float(r['pr_auc']):.3f}",f"{float(r['brier_score']):.3f}",f"{float(r['ece_15_bins']):.3f}"])
story.append(md_table(["|"+"|".join(r)+"|" for r in rows],doc.width))
story.append(PageBreak());story.append(Paragraph("Final six-model comparison",styles["ReportH3"]))
cmp=read_csv(BASE/"entropy_attention/tables/six_model_master_comparison.csv")
data=[["Model","Seed/provenance","Accuracy","Macro-F1","Cat recall","Attention IoU","SS-CAM IoU","HiRes IoU"]]
def fmt_result(x):
    try:
        if "±" in str(x):return str(x)
        return f"{float(x):.4f}"
    except (ValueError,TypeError):return str(x)
for r in cmp:data.append([r["model"],r["seed_status"],fmt_result(r["accuracy"]),fmt_result(r["macro_f1"]),fmt_result(r["cat_recall"]),fmt_result(r["attention_foreground_iou"]),fmt_result(r["ss_gradcam_iou"]),fmt_result(r["hirescam_iou"])])
story.append(md_table(["|"+"|".join(map(str,r))+"|" for r in data],doc.width))
story.append(Spacer(1,8));story.append(Paragraph("IEA-D2 per-seed held-out classification",styles["ReportH3"]))
iea=read_csv(BASE/"entropy_attention/predictions/full_test_classification.csv")
data=[["Seed","Best epoch","n","Accuracy","Macro-F1","Cat recall","Dog recall","ROC-AUC","PR-AUC","MCC"]]
for r in iea:
    if not r["model"].startswith("iea_"):continue
    data.append([r["seed"],r["validation_selected_epoch"],r["test_n"],f"{float(r['accuracy']):.3f}",f"{float(r['macro_f1']):.3f}",f"{float(r['cat_recall']):.3f}",f"{float(r['dog_recall']):.3f}",f"{float(r['roc_auc']):.3f}",f"{float(r['pr_auc']):.3f}",f"{float(r['mcc']):.3f}"])
story.append(md_table(["|"+"|".join(map(str,r))+"|" for r in data],doc.width))
story.append(Spacer(1,10));story.append(Paragraph("Validation and held-out segmentation metrics",styles["ReportH3"]))
seg=read_csv(BASE/"comparison_tables/segmentation.csv")
cols=["run","split","epoch","validation_foreground_iou","validation_mean_iou","foreground_iou","mean_iou","foreground_dice","pixel_accuracy"]
data=[["Run","Split","Epoch","Val fg IoU","Val mIoU","Test fg IoU","Test mIoU","Test Dice","Test pixel acc."]]
for r in seg:data.append([r.get("run",""),r.get("split",""),r.get("epoch",""),r.get("validation_foreground_iou","N/A"),r.get("validation_mean_iou","N/A"),r.get("foreground_iou","N/A"),r.get("mean_iou","N/A"),r.get("foreground_dice","N/A"),r.get("pixel_accuracy","N/A")])
story.append(md_table(["|"+"|".join(map(str,r))+"|" for r in data],doc.width))
story.append(Spacer(1,10));story.append(Paragraph("Five-example localization summaries",styles["ReportH3"]))
loc=read_csv(BASE/"comparison_tables/localisation.csv")
data=[["Model","Source","Target","n","IoU mean (SD)","Dice mean","Pointing","FAR","Coverage"]]
for r in loc:data.append([r["model"],r["source"],r["target"],r["sample_n"],f"{float(r['foreground_iou_mean']):.3f} ({float(r['foreground_iou_sample_sd']):.3f})",f"{float(r['dice_mean']):.3f}",f"{float(r['pointing_accuracy_mean']):.3f}",f"{float(r['far_mean']):.3f}",f"{float(r['foreground_coverage_mean']):.3f}"])
story.append(md_table(["|"+"|".join(r)+"|" for r in data],doc.width))
story.append(PageBreak());story.append(Paragraph("Five-example faithfulness summaries",styles["ReportH3"]))
faith=read_csv(BASE/"comparison_tables/faithfulness.csv")
data=[["Model","Method","Target","n","Insertion AUC mean (SD)","Deletion AUC mean (SD)","Random insertion","Random deletion","AUC difference"]]
for r in faith:data.append([r["model"],r["method"],r["target"],r["sample_n"],f"{float(r['insertion_auc_mean']):.3f} ({float(r['insertion_auc_sample_sd']):.3f})",f"{float(r['deletion_auc_mean']):.3f} ({float(r['deletion_auc_sample_sd']):.3f})",f"{float(r['random_insertion_auc_mean']):.3f}",f"{float(r['random_deletion_auc_mean']):.3f}",f"{float(r['insertion_deletion_difference_mean']):.3f}"])
story.append(md_table(["|"+"|".join(r)+"|" for r in data],doc.width))
story.append(Spacer(1,10));story.append(Paragraph("Computational cost",styles["ReportH3"]))
cost=read_csv(BASE/"comparison_tables/complexity.csv")
data=[["Model","Parameters","Train s","Batch-1 ms","SD ms","Batch-32 ms/img","U2-Net ms","SS-Grad-CAM ms","HiResCAM ms"]]
for r in cost:data.append([r.get("model",""),r.get("parameters","N/A"),r.get("training_seconds","N/A"),r.get("batch1_inference_ms_mean","N/A"),r.get("batch1_inference_ms_sample_sd","N/A"),r.get("batched32_inference_ms_per_image","N/A"),r.get("u2net_overhead_ms_mean","N/A"),r.get("ss_gradcam_ms_mean","N/A"),r.get("hirescam_ms_mean","N/A")])
story.append(md_table(["|"+"|".join(map(str,r))+"|" for r in data],doc.width))

# Full fixed-ID visual appendix: five architectures x five identical test samples.
story.append(PageBreak());story.append(Paragraph("Appendix A - fixed test-sample explanation panels",styles["ReportH2"]))
sample_ids=json.loads((BASE/"qualitative_comparisons/five_test_sample_ids.json").read_text())["ids"]
model_names=[("ordinary","Ordinary D2"),("kl040","KL alignment D2"),("multitask_lambda1","Multi-task lambda 1.0"),("sm_guided_adaptation","SM-ViT-inspired D2 adaptation"),("attention_bias_beta0p5","Attention-bias D2 beta 0.5")]
for key,label in model_names:
  for stem in sample_ids:
    p=BASE/f"explanations/fixed_five_sample_panels/{key}/{stem}_explanations.png"
    meta=p.parent/f"{stem}_prediction.json"
    pred=json.loads(meta.read_text()) if meta.exists() else {}
    story.append(PageBreak())
    truth=pred.get("true_label","?");guess=pred.get("prediction","?");conf=pred.get("confidence",float("nan"));correct=pred.get("correct",False)
    story.append(Paragraph(f"{label} | {stem} | true {truth} | predicted {guess} ({conf:.3f}) | {'correct' if correct else 'incorrect'}",styles["ReportH3"]))
    story.append(image_flow(p,doc.width,7.25*inch))

# Matched six-model rows for each of the five frozen examples, including IEA-D2.
story.append(PageBreak());story.append(Paragraph("Appendix B - six-model matched explanation comparisons",styles["ReportH2"]))
for stem in sample_ids:
    p=BASE/f"entropy_attention/plots/six_model_matched_{stem}.png"
    story.append(PageBreak())
    story.append(Paragraph(f"All six model families | {stem} | same RGB input and fixed test sample",styles["ReportH3"]))
    story.append(image_flow(p,doc.width,8.0*inch))

doc.build(story,onFirstPage=page_decor,onLaterPages=page_decor)
print(f"Wrote {PDF} with {len(story)} flowables.")
