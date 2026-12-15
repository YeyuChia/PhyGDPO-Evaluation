from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import math
out=Path('output/phygdpo')
for name,fn in [('R','Montserrat-Medium'),('B','arialbd')]:
    fm.registerFont(TTFont(name,'C:/Windows/Fonts/'+fn+'.ttf'))
P='#57068C';V='#7135A4';L='#F5EFFA';D='#24162F';G='#50475A';W='#FFFFFF'
T='#006A69';TL='#EAF7F5';A='#9988A9';edge='#D9CBE6'
pdf=canvas.Canvas(str(out/'PhyGDPO-flowcharts.pdf'))
pdf.setTitle('PhyGDPO | Study design and paired evaluation')
def init(w,h,name,title,desc):
    global a,path
    path=out/(name+'.svg')
    pdf.setPageSize((w/2,h/2));pdf.translate(0,h/2);pdf.scale(.5,-.5)
    a=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>']
    box(0,0,w,h,0,W)
def done():
    path.write_text('\n'.join(a+['</svg>']),encoding='utf8')
    pdf.showPage()
def box(x,y,w,h,r,f,s=None,lw=2):
    a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f or "none"}" stroke="{s or "none"}" stroke-width="{lw}"/>')
    if f: pdf.setFillColor(HexColor(f))
    if s: pdf.setStrokeColor(HexColor(s));pdf.setLineWidth(lw)
    pdf.roundRect(x,y,w,h,r,stroke=int(bool(s)),fill=int(bool(f)))
def line(coords,c,lw=3,arrow=False):
    points=' '.join(f'{x},{y}' for x,y in coords)
    a.append(f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="{lw}" stroke-linejoin="round" stroke-linecap="round"/>')
    pdf.setStrokeColor(HexColor(c));pdf.setLineWidth(lw);pdf.setLineJoin(1);pdf.setLineCap(1)
    pdf.lines([(x1,y1,x2,y2) for (x1,y1),(x2,y2) in zip(coords,coords[1:])])
    if arrow:
        x,y=coords[-1]
        poly([(x-13,y-9),(x+2,y),(x-13,y+9)],c)
def poly(points,c):
    a.append('<polygon points="'+' '.join(f'{x},{y}' for x,y in points)+f'" fill="{c}"/>')
    p=pdf.beginPath();p.moveTo(*points[0])
    for xy in points[1:]:p.lineTo(*xy)
    p.close();pdf.setFillColor(HexColor(c));pdf.drawPath(p,fill=1,stroke=0)
def txt(x,y,s,sz,c=D,b=False,center=False,limit=0):
    fn='B' if b else 'R';font='Arial, Helvetica, sans-serif' if b else 'Montserrat, Arial, sans-serif'
    w=fm.stringWidth(s,fn,sz)
    if limit and w>limit:print('width',round(w),limit,s)
    a.append(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{sz}" font-weight="{700 if b else 500}" text-anchor="{"middle" if center else "start"}" fill="{c}">{escape(s)}</text>')
    pdf.saveState();pdf.translate(x,y);pdf.scale(1,-1);pdf.setFillColor(HexColor(c));pdf.setFont(fn,sz)
    (pdf.drawCentredString if center else pdf.drawString)(0,0,s);pdf.restoreState()
def group(n): a.append(f'<g id="{n}">')
def end():a.append('</g>')
def play(x,y,c):
    box(x,y,47,34,5,None,c,3)
    poly([(x+18,y+8),(x+18,y+26),(x+32,y+17)],c)
def mark(x,y,c):
    line([(x-9,y),(x-2,y+7),(x+11,y-8)],c,4)
init(1600,760,'why-two-loras','Why test both LoRAs?','The released adapter tests robustness across seeds and judges. Our training run tests how the judges rank checkpoints. Both share the same frozen Wan base model.')
group('heading')
txt(44,78,'Why test both LoRAs?',55,P,True)
txt(44,129,'Using the authors’ weights keeps our own training choices out of the main comparison.',29,G,limit=1510)
end()
group('frozen-base')
box(42,297,312,238,20,P)
play(171,333,W)
txt(198,426,'Wan2.1-1.3B',38,W,True,True)
txt(198,479,'Frozen base model',25,W,False,True,276)
end()
group('branches')
line([(354,416),(407,416)],A,4)
for y,col in [(286,P),(546,T)]:
    line([(407,416),(407,y),(456,y)],col,4,True)
    line([(1003,y),(1070,y)],col,4,True)
box(399,408,16,16,8,A)
end()
for k,(top,c,f,tag,model,l1,l2,qs) in enumerate([
    (182,P,L,'MAIN EXPERIMENT','Authors’ released LoRA','Base vs. Base + PhyGDPO LoRA','180 Hard prompts, seeds 0 and 1',['Does the reported gain','hold across seeds','and judges?']),
    (442,T,TL,'CHECKPOINT EXPERIMENT','Our PhyGDPO LoRA','Base vs. 1k, 2k and 3k updates','180 Hard prompts, seed 0',['Do the judges agree','on which checkpoint','to keep?'])]):
    group(['released','self-trained'][k])
    box(466,top,537,208,15,f)
    txt(493,top+42,tag,21,c,True)
    txt(493,top+91,model,36,c,True,limit=490)
    txt(493,top+140,l1,26,D,limit=490)
    txt(493,top+178,l2,26,D,limit=490)
    for j,q in enumerate(qs):txt(1100,top+69+j*46,q,38,D,True,limit=468)
    end()
group('judges')
line([(44,688),(1556,688)],edge,2)
txt(800,735,'VideoPhy-2 AutoEval and Gemini Flash each score every video in both experiments.',27,P,True,True,1500)
end()
done()
init(1640,344,'experiment-1','Experiment 1. Paired evaluation of the released PhyGDPO LoRA','We paired Wan2.1-1.3B with the same model using the released LoRA for 180 Hard prompts and two seeds. Both judges scored all 720 videos. Each judge requires both SA and PC to be at least four out of five.')
for i,(x,s) in enumerate([(151,'Matched inputs'),(576,'Wan2.1-1.3B'),(1065,'Both judges'),(1463,'Joint pass')]):
    txt(x,43,s,33,P,True,True)
group('matched-inputs')
box(12,75,278,196,15,L)
txt(151,147,'180 Hard',39,P,True,True)
txt(151,186,'prompts',35,P,True,True)
txt(151,237,'Seeds 0 and 1',27,D,False,True)
txt(151,321,'VideoPhy-2',25,G,False,True)
end()
group('model-conditions')
line([(290,173),(326,173)],V,4)
for y,lab,fill,col in [(120,'Base',L,P),(226,'Base + released LoRA',P,W)]:
    line([(326,173),(326,y),(358,y)],V,4,True)
    box(369,y-45,414,90,13,fill)
    play(392,y-17,col)
    txt(609,y+10,lab,27,col,True,True,320)
    line([(783,y),(822,y),(822,173)],V,4)
txt(576,321,'360 pairs, 20 denoising steps',25,G,False,True,444)
end()
group('raters')
line([(822,173),(866,173)],V,4,True)
box(877,75,376,196,15,L)
txt(1065,131,'VideoPhy-2 AutoEval',31,P,True,True,355)
line([(907,173),(1223,173)],edge,2)
txt(1065,236,'Gemini Flash',31,P,True,True)
txt(1065,321,'720 videos per judge',25,G,False,True)
end()
group('pass-rule')
line([(1253,173),(1289,173)],V,4,True)
box(1300,75,326,196,15,TL)
mark(1354,132,T);mark(1354,217,T)
txt(1488,144,'SA ≥ 4',38,T,True,True)
txt(1488,229,'PC ≥ 4',38,T,True,True)
txt(1463,321,'Both scores out of 5',25,G,False,True)
end()
done()
pdf.save()
