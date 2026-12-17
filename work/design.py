from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit

for name,f,i in [('sans','HelveticaNeue',0),('med','HelveticaNeue',10),('bold','HelveticaNeue',1),('serif','Supplemental/Baskerville',0),('italic','Supplemental/Baskerville',2)]:
    pdfmetrics.registerFont(TTFont(name,'/System/Library/Fonts/'+f+'.ttc',subfontIndex=i))
W,H=960,1280
c=Canvas('outputs/Light-My-Cells-2-Poster.pdf',pagesize=(W,H))
c.setTitle('Seeing inside living cells without labels | Light My Cells 2')
c.setAuthor('Deepak Jain')
ink='#0C2426'; body='#22393A';muted='#475F5E';paper='#F8F8F3';teal='#006759'
def rect(x,y,w,h,color):
    c.setFillColor(HexColor(color));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def label(x,y,s,f='sans',pt=20,color=ink,track=0):
    t=c.beginText(x,H-y);t.setFont(f,pt);t.setCharSpace(track);t.setFillColor(HexColor(color));t.textOut(s);c.drawText(t)
    if x+pdfmetrics.stringWidth(s,f,pt)+track*(len(s)-1)>W-2:print('overflow',s)
def cap(x,y,s,color=teal):
    label(x,y,s,'bold',12,color,1.9)
def para(x,y,w,s,f='sans',size=19,leading=26,color=body):
    lines=simpleSplit(s,f,size,w)
    for i,line in enumerate(lines):label(x,y+leading*i,line,f,size,color)
    return y+(len(lines)-1)*leading
def line(x,y,w,col='#B5C9C2'):
    rect(x,y,w,.9,col)
def dot(x,y,color):
    c.setFillColor(HexColor(color));c.circle(x,H-y,4.8,fill=1,stroke=0)
rect(0,0,W,H,paper)
rect(0,0,W,484,'#09171a')
c.drawImage('work/hero2267.png',0,H-484,635.25,484)
rect(459,0,501,484,'#09171a')
x=490
cap(x,55,'LIGHT MY CELLS 2','#80E5D0')
label(803,55,'BEST FOCUS','med',12,'#D6E6E1',1.6)
line(x,75,420,'#436164')
label(x-3,155,'Seeing inside','serif',71,'#FFFFFF',-2)
label(x-3,226,'living cells','serif',71,'#FFFFFF',-2)
label(x-3,297,'without labels','italic',70,'#8FE6D3',-1.2)
label(x,342,'Deepak Jain','med',20,'#FFFFFF',.35)
para(x,384,415,'How much can a single microscope image reveal about structures hidden inside a living cell?',size=22,leading=30,color='#E0ECE8')
for lx,txt,col in [(50,'Nucleus','#5478E9'),(164,'Mitochondria','#EC6B3A'),(315,'Actin','#009D83')]:
    dot(lx+4,510,col);label(lx+17,515,txt,'med',15)
label(490,515,'Measured fluorescence   /   Three channels in false color','sans',15,muted)
line(50,538,860)
label(50,589,'Why it matters','serif',38,ink,-.6)
label(490,589,'Our approach','serif',38,ink,-.6)
para(50,625,400,'Watching cells grow and divide can take hours. Fluorescent tags make hidden structures visible, but some tags alter cell behavior. Repeated exposure to intense light can also damage cells. Fewer fluorescence recordings could reduce that risk.',size=18.7,leading=25)
para(490,625,420,'We train an AI model on two views of the same cells, one in transmitted light and one in fluorescence. From transmitted light alone, it estimates the signals for nuclei, mitochondria, actin and tubulin. We compare those estimates with measurements from new cells.',size=18.7,leading=25)
line(50,781,860)
label(50,832,'Where are the mitochondria?','serif',40,ink,-.8)
cap(716,829,'ONE FIELD   /   3 VIEWS')
for i,(num,txt) in enumerate([('01','Transmitted light'),('02','Model prediction'),('03','Measured fluorescence')]):
    xx=50+i*291
    c.drawImage('work/panel-2267-'+str(i)+'.png',xx,H-850-278,278,278)
    label(xx,1156,num,'bold',14,teal)
    label(xx+29,1156,txt,'med',17,ink)
para(50,1191,860,'In this example, the model locates the main cluster but blurs the fine strands. The measured image shows a gap near the center that the prediction partly fills in.',size=17,leading=22)
line(50,1234,860)
label(50,1258,'France BioImaging   /   Light My Cells 2   /   Study 57, field 2267, z5   /   Crops scaled separately for display','sans',12.6,muted)
c.linkURL('https://lightmycells2.grand-challenge.org/',(50,8,474,40),relative=0,thickness=0)
c.showPage()
c.save()
