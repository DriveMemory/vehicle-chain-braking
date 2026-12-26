"""Vector plots from deterministic geometry or the tabulated study outputs.
Run as /usr/bin/python3 src/draw.py from the study directory on Linux.
Uses ReportLab, standard library and regular/bold Liberation Sans fonts."""
import math,csv,os,sys,json
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.colors import HexColor
F=Path('figs')
F.mkdir(exist_ok=True)
root=Path(os.getenv('FONT_DIR','/usr/share/fonts/truetype/liberation'))
for short,full in zip(['L','B','I'],['Regular','Bold','Italic']):
    pdfmetrics.registerFont(TTFont(short,str(root/('LiberationSans-'+full+'.ttf'))))
fg='#182D40';muted='#435567';white='#FFFFFF';blue='#006998';orange='#B4471B'
green='#09795C';purple='#6F4999';rust='#9E3928';gray='#69788A'
linec='#CFD9DE';pale='#EEF3F6';rose='#FCEDE7'
W=448.
def rows(k):
    with open('results/'+k+'.csv',encoding='utf-8') as f:
        def number(s):
            if not s:return None
            try:return float(s)
            except ValueError:return s
        return [{k:number(x) for k,x in v.items()} for v in csv.DictReader(f)]
def get(rs,**kw):
    return [a for a in rs if all(a[k]==v for k,v in kw.items())]
def start(name,title,height):
    global doc,H,notes
    notes=[]
    H=height
    doc=canvas.Canvas(str(F/(name+'.pdf')),pagesize=(W,H),invariant=1,pageCompression=1,initialFontName='L',initialFontSize=9)
    doc.setTitle(title)
    doc.setAuthor('')
    doc.setCreator('Reproducible plot script')
    doc.setLineCap(1)
    doc.setLineJoin(1)
def end():
    doc.showPage()
    doc.save()
def text(x,y,s,size=9.,font='L',width=None,align='l',color=fg):
    s=str(s)
    assert min(size,8.6)>=8.6
    assert all(ord(ch) in pdfmetrics.getFont(font).face.charWidths for ch in s),s
    sw=pdfmetrics.stringWidth(s,font,size)
    if width is not None:assert sw<=width+.1,(s,sw,width)
    if align=='r':x-=sw
    if align=='c':x-=sw*.5
    assert x>=0. and x+sw<=W+.01 and y+size*.81<=H and y-.24*size>0.,(x,y,s,sw)
    box=(x,y-size*.21,x+sw,y+size*.72)
    for box2,t in notes:
        if (min(box2[2],box[2])>max(box2[0],box[0])+.15 and
            min(box2[3],box[3])>max(box2[1],box[1])+.15):
            raise ValueError(('text collision',t,s,box2,box))
    notes.append((box,s))
    doc.setFillColor(HexColor(color))
    doc.setFont(font,size)
    doc.drawString(x,y,s)
def seg(a,b,c,d,col=fg,lw=.75,dash=()):
    doc.setStrokeColor(HexColor(col)); doc.setLineWidth(lw);doc.setDash(list(dash))
    doc.line(a,b,c,d)
def rect(x,y,w,h,col):
    doc.setFillColor(HexColor(col));doc.rect(x,y,w,h,fill=1,stroke=0)
def path(points,col=fg,lw=1.45,dash=()):
    doc.setStrokeColor(HexColor(col));doc.setLineWidth(lw);doc.setDash(list(dash))
    p=doc.beginPath()
    for i,(x,y) in enumerate(points):
        if i==0:p.moveTo(x,y)
        else:p.lineTo(x,y)
    doc.drawPath(p,stroke=1,fill=0)
def marker(x,y,col=blue,m='o',r=2.15,hollow=False):
    doc.setStrokeColor(HexColor(col))
    doc.setFillColor(HexColor(white if hollow else col));doc.setLineWidth(.95);doc.setDash([])
    if m=='o':doc.circle(x,y,r,stroke=1,fill=1)
    elif m=='s':doc.rect(x-r,y-r,2*r,2*r,stroke=1,fill=1)
    elif m in ('d','^','v'):
        p=doc.beginPath()
        pts={'d':[(x,y+1.28*r),(x+r,y),(x,y-1.28*r),(x-r,y)],
            '^':[(x,y+1.22*r),(x+r,y-.86*r),(x-r,y-.86*r)],
            'v':[(x,y-1.22*r),(x+r,y+.86*r),(x-r,y+.86*r)]}
        for i,(a,b) in enumerate(pts[m]):
            if i==0:p.moveTo(a,b)
            else:p.lineTo(a,b)
        p.close();doc.drawPath(p,stroke=1,fill=1)
    elif m=='+':
        seg(x-r,y,x+r,y,col,1.1);seg(x,y-r,x,y+r,col,1.1)
    else:raise ValueError(m)
def legend(x,y,s,col,m='',hollow=False,dash=(),rule=True,fs=8.8):
    if rule:seg(x,y+2.9,x+13,y+2.9,col,1.35,dash)
    if m:marker(x+6.5,y+2.9,col,m,2,hollow)
    text(x+17,y,s,fs,color=fg)
def panel(x,y,a,s):
    text(x,y,a,10.4,'B',color=fg)
    text(x+15,y,s,9.9,'B',color=fg)
class Ax:
    def __init__(self,x0,x1,y0,y1,xb,yb,lx=False,ly=False):
        self.l,self.r,self.b,self.t=x0,x1,y0,y1
        self.fx=math.log2 if lx else lambda x:x
        self.fy=math.log10 if ly else lambda y:y
        self.x0,self.x1=map(self.fx,xb)
        self.y0,self.y1=map(self.fy,yb)
    def X(self,x):return self.l+(self.r-self.l)*(self.fx(x)-self.x0)/(self.x1-self.x0)
    def Y(self,y):return self.b+(self.t-self.b)*(self.fy(y)-self.y0)/(self.y1-self.y0)
    def dot(self,x,y,*args,**kwargs):marker(self.X(x),self.Y(y),*args,**kwargs)
    def hline(self,y,*args):seg(self.l,self.Y(y),self.r,self.Y(y),*args)
    def trace(self,pts,col=blue,lw=1.4,dash=(),m='',r=1.9,hollow=False,rule=True):
        pts=[(self.X(x),self.Y(y)) for x,y in pts]
        for x,y in pts:
            assert self.l-.05<=x<=self.r+.05 and self.b-.05<=y<=self.t+.05,(x,y,self.l,self.r,self.b,self.t)
        if rule:path(pts,col,lw,dash)
        if m:
            for x,y in pts:marker(x,y,col,m,r,hollow)
    def base(self,xt,yt,xlabel,xsize=8.8,ysize=8.8,y0=5.5):
        for y in yt:
            a,t=y if isinstance(y,tuple) else (y,str(y))
            yy=self.Y(a)
            if yy>self.b+.1:seg(self.l,yy,self.r,yy,linec,.56)
            text(self.l-5,yy-2.9,t,ysize,align='r',color=muted)
        for x in xt:
            a,t=x if isinstance(x,tuple) else (x,str(x))
            xx=self.X(a)
            seg(xx,self.b,xx,self.b-2.8,muted,.65)
            text(xx,self.b-12.9,t,xsize,align='c',color=muted)
        seg(self.l,self.b,self.r,self.b,muted,.76)
        seg(self.l,self.b,self.l,self.t,muted,.76)
        if xlabel:text((self.l+self.r)/2,y0,xlabel,9.1,'L',align='c')
def fig1():
    start('fig1_paths','Minimum free clearance and exact demands along three chains',194)
    panel(2,183,'a','Clearance (m)')
    panel(177,183,'b','Demand (s), 2 links')
    panel(302,183,'c','Demand (s), 4 links')
    legend(8,165,'Constant rate',blue,'o',True)
    legend(103,165,'One switch',orange,'d',True,(4,2))
    legend(199,165,'Endpoint test',gray,'',(False),(1.2,2.2))
    legend(297,165,'Braking range B',fg,'',False,(6,2))
    a=Ax(22,157,34,152,(0,8),(-2.6,11.1))
    rect(a.l,a.b,a.r-a.l,a.Y(0)-a.b,rose)
    a.base([0,2,4,6,8],[(-2,'−2'),0,5,10],'Time since first onset (s)')
    a.hline(0,muted,.77)
    def s(t,b,v=21.):
        tt=min(max(t,0.),v/b)
        return tt*(v-.5*b*tt)
    rate=1/(1/3-2*.60/21)
    delay=7*(1-math.sqrt(.6/2))
    data=[]
    for i in range(401):
        t=i/50
        base=10.5+s(t,3)-21*min(1,t)
        c=base-s(t-1,rate)
        sw=base-s(min(t-1,delay),3)-s(t-1-delay,7,21-3*delay)
        data.append((t,c,sw,base-s(t-1,3)))
    assert abs(c-2.1)<1.e-10 and abs(sw-c)<1.e-10 and min(t[1] for t in data)>0 and min(t[2] for t in data)<0
    a.trace([(q[0],q[1]) for q in data],blue,1.55)
    a.trace([(q[0],q[2]) for q in data],orange,1.55,(4,2))
    for j,col,m in [(1,blue,'o'),(2,orange,'d')]:
        best=min(data,key=lambda x:x[j])
        a.dot(best[0],best[j],col,m,2.2,True)
    text(a.X(7.97),a.Y(2.1)+6,'2.10 m',8.7,'B',align='r',color=muted)
    for left,right,gaps in [(196,285,[.5,.16]),(322,441,[.5,.5,.5,.65])]:
        n=len(gaps)
        ax=Ax(left,right,34,152,(-.12,n+.16),(0,2.36))
        rect(ax.l,ax.Y(2),ax.r-ax.l,ax.t-ax.Y(2),rose)
        ax.base(range(n+1),[0,1,2],'Vehicle index')
        ax.hline(2,fg,1.05,(5,2))
        C=S=E=0.;pts=[(0,C,S,E)]
        for j,h in enumerate(gaps):
            C+=1-h+max(0,.5-h)**2/h
            S=1-h+max(S,2*max(0,1-h-.125)**2)
            E+=1-h
            pts.append((1+j,C,S,E))
        if n==2:assert abs(C-2.0625)<1e-9 and abs(S-1.86245)<1e-9
        else:assert abs(C-1.85)<1e-9 and abs(S-2.13125)<1e-9
        # The endpoint curve is identical to C for all but the last link in b.
        for j,col,m,dash in [(1,blue,'o',()),(2,orange,'d',(4,2))]:
            ax.trace([(p[0],p[j]) for p in pts],col,1.4,dash,m,2.25,True)
        if n==2:
            ax.trace([(p[0],p[3]) for p in pts[1:]],gray,1.4,(1.2,2.2))
            ax.dot(2,1.34,gray,'s',1.95,True)
    end()
def fig2():
    start('fig2_passage','Crossover and first-passage survival functions',209)
    panel(2,198,'a','Scaled mean passage length')
    panel(232,198,'b','Survival probability')
    legend(2,179,'Diffusion',fg)
    legend(69,179,'m = 32',blue,'o',True,rule=False)
    legend(122,179,'m = 128',orange,'d',False,rule=False)
    legend(3,166,'Nearest level, m = 128',green,'s',True,(4,2))
    legend(235,179,'χ = 0',fg,'o',True)
    legend(288,179,'χ = 1',blue,'s',True)
    legend(341,179,'χ = 4',orange,'d',True)
    legend(394,179,'χ = 8',purple,'^',True)
    text(238,166,'Lines, diffusion     Symbols, finite m',8.7,color=muted)
    ax=Ax(27,210,34,154,(.22,75),(.02,1.36),True,True)
    ax.base([(.25,'0.25'),1,4,16,64],[(.03,'0.03'),(.1,'0.1'),(.3,'0.3'),1],'Relative cell width χ')
    xx=[2**(-2+8*i/200) for i in range(201)]
    ax.trace([(x,2*(x+math.expm1(-x))/x**2) for x in xx],fg,1.32)
    a=rows('finite')
    for typ,inv,col,mark,open_,rule in [('near',128,green,'s',True,True),('x',32,blue,'o',True,False),('x',128,orange,'d',False,False)]:
        pts=sorted((p['chi'],p['scaled']) for p in get(a,grid=typ,law='U',inv=inv,alpha=0))
        ax.trace(pts,col,1.1,(4,2),mark,2.65 if inv==32 else 1.75,open_,rule)
    ax=Ax(257,438,34,154,(0.,2.),(0.,1.015))
    ax.base([0,.5,1,1.5,2],[0,.25,.5,.75,1],'Rescaled vehicle index s')
    a=rows('distribution')
    for c,col,mark,j in [(0,fg,'o',11),(1,blue,'s',15),(4,orange,'d',10),(8,purple,'^',6)]:
        pts=get(a,chi=c)
        ax.trace([(0.,1.)]+[(p['t'],p['lim']) for p in pts],col,1.25)
        ax.trace([(p['t'],p['mc' if c==0 else 'exact']) for p in pts[j::10] if p['t']<1.18 or c<=1],
                 col,m=mark,r=1.93,hollow=True,rule=False)
    end()
def fig3():
    start('fig3_density','Density of levels and gain relative to uniform placement',208)
    panel(2,197,'a','Grid position G(u)')
    panel(231,197,'b','Mean gain over equal spacing in x (%)')
    legend(4,178,'Uniform rate',orange,'',False,(4,2))
    legend(97,178,'Uniform time',green,'',False,(1.4,2))
    legend(4,165,'Uniform in x',fg,'',False,(5,2,1,2))
    legend(97,165,'Optimum, χ = 8',blue)
    legend(234,178,'Sharp bound',fg)
    legend(323,178,'m = 32',purple,'^',True,rule=False)
    legend(384,178,'m = 64',blue,'s',True,rule=False)
    legend(234,165,'m = 128',orange,'o',False,rule=False)
    ax=Ax(26,208,34,153,(0,1),(0,1))
    ax.base([0,.25,.5,.75,1],[0,.25,.5,.75,1],'Fractional rank u')
    xx=[j/200. for j in range(201)]
    for fn,col,dash in [(lambda u:7*u/(3+4*u),orange,(4,2)),(lambda u:u*u,green,(1.4,2)),(lambda u:u,fg,(5,2,1,2))]:
        ax.trace([(u,fn(u)) for u in xx],col,1.3,dash)
    env=get(rows('envelope'),chi=8)[0]
    k,C,ct=env['k'],env['A'],math.cos(env['t'])
    def rank(u):
        return .5+C*C*((.5+ct*ct)*u+math.sin(2*k*u)/(4*k)-2*ct*math.sin(k*u)/k)
    ax.trace([(rank(p['u']),p['y']) for p in get(rows('optimal_density'),chi=8)],blue,1.55)
    ax=Ax(253,439,34,153,(.22,76),(-.55,6.4),True)
    ax.base([(.25,'0.25'),1,4,16,64],[0,2,4,6],'Relative cell width χ')
    ax.hline(0,muted,.8)
    a=rows('envelope')
    ax.trace([(p['chi'],p['rel_uniform']) for p in a if .25<=p['chi']<=64],fg,1.55)
    a=rows('extra_grids')
    for c,col,mark,hollow in [(32,purple,'^',True),(64,blue,'s',True),(128,orange,'o',False)]:
        off={32:-3.7,64:0,128:3.7}[c]
        for p in get(a,inv=c):
            marker(ax.X(p['chi'])+off,ax.Y(p['rel_uniform']),col,mark,1.9,hollow)
    txt=('%+.3f%%'%get(a,inv=32,chi=64)[0]['rel_uniform']).replace('-','−')
    text(ax.X(19),ax.Y(.30),txt,8.6,'B',align='r',color=purple)
    seg(ax.X(21),ax.Y(.36),ax.X(64)-7,ax.Y(.01),purple,.72)
    end()


def fig4():
    start('fig4_cap','Best mean length under a limit on worst delay loss',201)
    panel(1,190,'a','Level density at χ = 8')
    panel(229,190,'b','Best mean gain over uniform (%)')
    legend(4,171,'Uniform',fg,'',False,(4,2))
    legend(90,171,'No limit on loss',orange,'',False,(1,2))
    legend(4,158,'Bounded loss, γ = 1.25',blue)
    legend(232,171,'χ = 8',blue,'o')
    legend(293,171,'χ = 16',purple,'^',True,(5,2))
    legend(363,171,'χ = 1',green,'s',True,(1,2))
    legend(232,158,'No limit on loss at χ = 8',orange,'',False,(1,2))
    ax=Ax(26,208,34,146,(0.,1.),(0.,1.41))
    ax.base([0,.25,.5,.75,1],[0,.4,.8,1,1.2],'Normalized distance saved y')
    ax.hline(1,fg,1.1,(4,2))
    ax.trace([(p['y'],p['w']) for p in get(rows('optimal_density'),chi=8)],orange,1.5,(1,2))
    ax.trace([(p['y'],p['density']) for p in get(rows('cap_density'),chi=8,gamma=1.25)],blue,1.7)
    text(ax.X(.5),ax.Y(.41),'Density floor 0.8',8.8,'B',align='c',color=blue)
    for k in [-1,1]:
        seg(ax.X(.5+k*.21),ax.Y(.46),ax.X(.5+k*.39),ax.Y(.752),blue,.78)
    ax=Ax(251,439,34,146,(.986,4.12),(-.15,6.25),True)
    ax.base([1,1.25,1.5,2,3,4],[0,1,2,3,4,5,6],'Allowed worst loss / minimum, γ')
    data=rows('cap')
    point=get(data,chi=8,gamma=1.25)[0]
    ax.hline(100*(point['unconstrained']/point['uniform']-1),orange,1.2,(1,2))
    for chi,col,mark,dash in [(16,purple,'^',(5,2)),(1,green,'s',(1,2)),(8,blue,'o',())]:
        pts=[(1.,0.)]+[(a['gamma'],a['gain_pct']) for a in get(data,chi=chi) if 1.05<=a['gamma']<=4]
        ax.trace(pts,col,1.3,dash,mark,2.05,chi!=8)
    y0=point['gain_pct']
    marker(ax.X(1.25),ax.Y(y0),blue,'o',3.25)
    text(ax.X(1.055),ax.Y(4.40),('%.2f%%'%y0),9.1,'B',color=blue)
    seg(ax.X(1.167),ax.Y(4.25),ax.X(1.236),ax.Y(y0+.31),blue,.8)
    end()

def fig5():
    start('fig5_levels','Effect of the number of braking levels on measured gap sequences',193)
    legend(36,180,'Uniform saving, sustained',blue,'o',False)
    legend(181,180,'Uniform rate, sustained',orange,'s',True,(4,2))
    legend(314,180,'Uniform time, switched',purple,'^',True,(1,2))
    for j,(k,site,s) in enumerate([('a','I-80','I80'),('b','US-101','US101')]):
        d=225*j
        rec=rows('road/'+s+'_main')[0]
        panel(d+3,160,k,site)
        text(d+214,160,'Loss relative to continuum (%)',8.8,align='r',color=muted)
        ax=Ax(d+30,d+210,31,148,(.95,34.2),(.042,45),True,True)
        ax.base([1,2,4,8,16,32],[(.05,'0.05'),.1,.2,.5,1,2,5,10,20,40],'Number of intervals, K')
        for pre,mode,color,mark,style,hollow in [('Ss','S',purple,'^',(1,2),True),('B','C',orange,'s',(4,2),True),('C','C',blue,'o',(),False)]:
            pts=[]
            for m in [1,2,4,8,16,32]:
                ok=rec[pre+str(m)] if m>1 else rec['D']
                pts.append((m,100*(rec[mode]-ok)/rec[mode]))
            ax.trace(pts,color,1.32,style,mark,2.1,hollow)
    end()

def fig6():
    start('fig6_prefix','Feasible length in a fixed cohort of sixteen-link chains',202)
    legend(14,190,'Two levels, observed order',orange,'s',True,(4,2))
    legend(161,190,'Two levels, random order',blue,'o',False,(1,2))
    legend(301,190,'0.2 s clock, observed order',green,'d')
    seq=rows('prefix_survival')
    for j,(site,label) in enumerate([('US101','US-101'),('I90S','I-90/94 stationary')]):
        x=224*j
        pts=sorted(get(seq,source=site,n=16),key=lambda p:p['k'])
        assert len(pts)==17
        panel(2+x,170,'ab'[j],label)
        text(x+215,170,'%d chains'%int(pts[0]['N']),8.8,'L',color=muted,align='r')
        a=Ax(x+30,x+213,33,157,(-.15,16.25),(29,102))
        a.base([0,2,4,6,8,10,12,14,16],[30,40,50,60,70,80,90,(100,'100%')],'Number of followers, k')
        for name,col,mark,dash,hollow in [('T',green,'d',(),False),('shuffled',blue,'o',(1,2),False),('D',orange,'s',(4,2),True)]:
            levels=[(p['k'],100*p[name]/(1 if name=='shuffled' else p['N'])) for p in pts]
            a.trace(levels,col,1.23,dash,mark,1.85,hollow)
    end()

def fig7():
    import gzip,bisect
    start('fig7_delay','Feasibility changes with the interval between successive responses',204)
    legend(26,190,'Two sustained levels',orange,'s',True,(4,2))
    legend(155,190,'0.2 s switching clock',green,'d',False,(2,1.6))
    legend(297,190,'Sustained continuum',blue,'o',False)
    for j,(k,site,s) in enumerate([('a','I-80','I80'),('b','US-101','US101')]):
        d=j*225
        with gzip.open('results/road/'+s+'_limits.csv.gz','rt') as f:z=list(csv.DictReader(f))
        panel(d+3,170,k,site)
        text(d+212,170,'Feasible chains (%)',8.8,align='r',color=muted)
        ax=Ax(d+30,d+210,32,157,(.3,2.7),(0,100))
        ax.base([.5,1,1.5,2,2.5],[0,20,40,60,80,100],'Delay per link (s)')
        def stairs(a):
            p=[(.3,100*(1-bisect.bisect_right(a,.3)/len(z)))]
            for i,t in enumerate(a):
                if .3<t<=2.7:p.extend([(t,100*(1-i/len(z))),(t,100*(1-(1+i)/len(z)))])
            p.append((2.7,p[-1][1]))
            return p
        def poly(points,col):
            p=doc.beginPath()
            for it,(r,v) in enumerate(points):
                if it:p.lineTo(ax.X(r),ax.Y(v))
                else:p.moveTo(ax.X(r),ax.Y(v))
            p.close();doc.setFillColor(HexColor(col));doc.drawPath(p,stroke=0,fill=1)
        data={a:sorted(float(r[a]) for r in z) for a in ['D','C','T']}
        v={a:stairs(b) for a,b in data.items()}
        poly(v['D']+list(reversed(v['C'])),'#FAE2CD')
        for y0 in [20,40,60,80]:ax.hline(y0,linec,.48)
        for a,c,m,dash,hollow in [('D',orange,'s',(4,2),True),('C',blue,'o',(),False),('T',green,'d',(2,1.6),False)]:
            ax.trace(v[a],c,1.1,dash)
            loc={'D':[.7,1.,1.3,1.6,1.9,2.2],'C':[.6,1.1,1.5,1.9,2.3],'T':[.85,1.3,1.7,2.1,2.5]}[a]
            for t in loc:
                a0=data[a]
                ax.dot(t,100*(1-bisect.bisect_right(a0,t)/len(z)),c,m,1.9,hollow)
        label='%.3f s'%(sum(float(x['C'])-float(x['D']) for x in z)/len(z))
        text(d+40,62,'Mean loss',8.8,color=muted)
        text(d+40,47,label,10.4,'B',color=orange)
    end()


if __name__=='__main__':
    for i in (sys.argv[1:] or ['1','2','3','4','5','6','7']):globals()['fig'+i]()

