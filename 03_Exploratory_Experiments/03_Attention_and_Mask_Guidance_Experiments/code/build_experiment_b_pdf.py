from pathlib import Path
import os,re,textwrap
import fitz
from matplotlib import get_data_path

ROOT=Path(os.environ.get('EXPERIMENT_B_ROOT','results/experiment_B_validation_faithfulness_20261028_02'))
MD=ROOT/'REPORT.md';PDF=ROOT/'REPORT.pdf';FONT=Path(get_data_path())/'fonts/ttf/DejaVuSans.ttf'
W,H=612,792;LEFT,RIGHT=48,564;TOP,BOTTOM=54,742

def plain(s):
 s=re.sub(r'!\[([^\]]*)\]\(([^)]+)\)',r'\1',s)
 s=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'\1',s)
 return s.replace('**','').replace('`','').replace('  ',' ')
def wrap(text,font,size,maxw):
 words=text.split();lines=[];cur=''
 for word in words:
  candidate=(cur+' '+word).strip()
  if cur and font.text_length(candidate,fontsize=size)>maxw:
   lines.append(cur);cur=word
  else:cur=candidate
 if cur:lines.append(cur)
 return lines
def main():
 doc=fitz.open();page=doc.new_page(width=W,height=H);y=TOP;font=fitz.Font(fontfile=str(FONT));code=False
 def newpage():
  nonlocal page,y
  page=doc.new_page(width=W,height=H);y=TOP
 for raw in MD.read_text(encoding='utf-8').splitlines():
  s=raw.strip()
  if not s: y+=7;continue
  if s.startswith('```'):code=not code;continue
  im=re.match(r'!\[([^\]]*)\]\(([^)]+)\)',s)
  if im:
   rel=im.group(2);img=ROOT/rel
   if img.exists():
    newpage();cap=im.group(1);rect=fitz.Rect(36,80,576,690);page.insert_image(rect,filename=str(img),keep_proportion=True);page.insert_textbox(fitz.Rect(48,700,564,752),cap,fontname='DejaVu',fontfile=str(FONT),fontsize=10,align=1);newpage()
   continue
  if s.startswith('#'):
   level=len(s)-len(s.lstrip('#'));txt=plain(s.lstrip('# '));fs=19 if level==1 else 14 if level==2 else 11.5
   y+=5
  elif s.startswith('|'):
   if y>BOTTOM-200:newpage()
   if set(s.replace('|','').replace(':','').replace('-','').replace(' ',''))==set():continue
   txt=plain(s.replace('|','  |  '));fs=7.5
  elif s.startswith('- '):txt='• '+plain(s[2:]);fs=9.3
  else:txt=plain(s);fs=8.5 if code else 9.2
  fsz=7.5 if s.startswith('|') else fs
  lines=wrap(txt,font,fsz,RIGHT-LEFT)
  lh=fsz*1.38
  if y+lh*len(lines)>BOTTOM:
   newpage()
  for line in lines:
   page.insert_text((LEFT,y+fsz),line,fontname='DejaVu',fontfile=str(FONT),fontsize=fsz,color=(.10,.12,.16));y+=lh
  y+=3 if s.startswith('#') else 1
 # Consistent page number footer.
 for i,p in enumerate(doc):
  p.draw_line((LEFT,760),(RIGHT,760),color=(.72,.76,.80),width=.5)
  p.insert_text((LEFT,777),'Experiment B · Oxford-IIIT Pets',fontname='DejaVu',fontfile=str(FONT),fontsize=7,color=(.35,.39,.44))
  p.insert_text((RIGHT-45,777),f'{i+1} / {len(doc)}',fontname='DejaVu',fontfile=str(FONT),fontsize=7,color=(.35,.39,.44))
 doc.set_metadata({'title':'Experiment B: Attention Alignment, Cat Recall, and Explanation Faithfulness','author':'B.Tech research project','subject':'Oxford-IIIT Pets Vision Transformer study'})
 doc.save(PDF,garbage=4,deflate=True);doc.close();print(PDF)
if __name__=='__main__':main()
