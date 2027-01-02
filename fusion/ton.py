"""Ton eines Fusionsvideos, komplett berechnet (keine Samples, keine fremde Musik): python3 ton.py <sim.json> <aus.wav>"""
import sys,json
import numpy as np
from scipy.signal import butter,sosfilt,fftconvolve
from scipy.io import wavfile
SR=44100;D=json.load(open(sys.argv[1]));TH=D["th"];BPM=TH["bpm"];ROOT=TH["root"];DUR=D["dauer"]+.3;N=int(DUR*SR);rg=np.random.default_rng(5)
ev=D["ev"];tS=next(e["t"] for e in ev if e["k"]=="suspense");tF=next(e["t"] for e in ev if e["k"]=="final");B=60/BPM;BAR=4*B
T=lambda d:np.arange(int(d*SR))/SR
mf=lambda m:440*2**((m-69)/12)
def flt(x,lo=None,hi=None,o=2):
    if lo and hi: s=butter(o,[lo,min(hi,20000)],"band",fs=SR,output="sos")
    elif lo: s=butter(o,lo,"high",fs=SR,output="sos")
    else: s=butter(o,min(hi,20000),"low",fs=SR,output="sos")
    return sosfilt(s,x)
def phs(f): return 2*np.pi*np.cumsum(f)/SR
def saw(f,t,det=(0,)):
    return sum(2*((f*2**(c/1200)*t+i*.37)%1)-1 for i,c in enumerate(det))/len(det)
bus={k:np.zeros((N,2)) for k in("musik","fx","hall")}
def put(x,t,g=1,pan=0,b="fx",send=0.):
    i=int(t*SR)
    if i<0 or i>=N: return
    x=x[:N-i];L=np.cos((pan+1)*np.pi/4);R=np.sin((pan+1)*np.pi/4);st=np.stack([x*L,x*R],1)*g*1.3
    bus[b][i:i+len(x)]+=st
    if send: bus["hall"][i:i+len(x)]+=st*send
def fin(x,a=.003,r=.02):
    n=min(int(a*SR),len(x)//2);m=min(int(r*SR),len(x)//2);x=x.copy();x[:n]*=np.linspace(0,1,n);x[-m:]*=np.linspace(1,0,m);return x
# ---- Musik: Akkordfolge in Moll, baut sich mit dem Spielfortschritt auf
CH=[(0,3,7,10),(-4,0,3,7),(3,7,10,14),(-2,2,5,9)];PENT=[0,3,5,7,10]
ak=lambda t:CH[int(t/BAR)%4]
def kick(g=1):
    t=T(.32);return fin(np.sin(phs(46+130*np.exp(-t*38)))*np.exp(-t*11)+.25*flt(rg.standard_normal(len(t)),2000)*np.exp(-t*240))*g
def clap():
    t=T(.25);n=flt(rg.standard_normal(len(t)),900,5200);e=sum(np.exp(-np.maximum(t-d,0)*60)*(t>=d) for d in(0,.011,.023))*.5+np.exp(-t*19)*.6;return fin(n*e)
def hat(op=0):
    t=T(.22 if op else .06);return fin(flt(rg.standard_normal(len(t)),7500)*np.exp(-t*(16 if op else 75)))
def pluck(m,d=.35,br=1.):
    t=T(d);f=mf(m);return fin(sum(np.sin(2*np.pi*f*k*t+.3*k)*np.exp(-t*(7+4*k/br))/k**1.15 for k in range(1,7))*.6)
def pad(ch,d):
    t=T(d);x=sum(saw(mf(ROOT+12+c),t,(-9,0,8)) for c in ch)/4;return fin(flt(x,140,1500),.12,.15)
def bass(m,d):
    t=T(d);f=mf(m);return fin((np.sin(2*np.pi*f*t)+.5*flt(saw(f,t,(-5,5)),None,420))*np.exp(-t*3),.004,.03)
K,CL,HH,HO=kick(),clap(),hat(),hat(1)
side=np.ones(N)
def duck(t,d=.55,l=.3):
    i=int(t*SR);n=int(l*SR);e=1-d*np.exp(-np.arange(n)/SR*9);m=min(n,N-i)
    if m>0: side[i:i+m]=np.minimum(side[i:i+m],e[:m])
def beat_block(t0,t1,lvl):
    nb=int(np.ceil((t1-t0)/B));
    for b in range(nb):
        t=t0+b*B
        if t>=t1-.05: break
        L=lvl(t);c=ak(t)
        if L>.10: put(K,t,.62*min(1,L*1.6),b="musik");duck(t,.5*min(1,L*1.8))
        if L>.45 and b%2==1: put(CL,t,.26,.05,"musik",.2)
        if L>.28: put(HH,t+B/2,.17,.25,"musik")
        if L>.62: [put(HH,t+B*q,.09,-.3,"musik") for q in(.25,.75)]
        if L>.75: put(HO,t+B/2,.1,-.15,"musik")
        if L>.06:
            for q in((0,.5) if L<.6 else(0,.5,.75)): put(bass(ROOT-12+c[0]+(12 if q==.75 else 0),B*.42),t+q*B,.30,0,"musik")
        st=4 if L>.5 else 2
        for q in range(st):
            k=(b*st+q);nt=(c+tuple(x+12 for x in c))[[0,2,1,3,4,2,5,3][k%8]];put(pluck(ROOT+24+nt,.3,.4+L*1.6),t+q*B/st,.07+.10*L,.55*np.sin(k*1.3),"musik",.3)
        if b%4==0: put(pad(c,min(BAR,t1-t)),t,.15+.13*L,0,"musik",.25)
beat_block(0,tS,lambda t:.12+.88*(t/tS)**1.05)
# ---- Effekte
def bell(m,d=1.1,bright=1):
    t=T(d);f=mf(m);return fin(sum(a*np.sin(2*np.pi*f*r*t)*np.exp(-t*q) for r,a,q in((1,1,4.5),(2,.45*bright,6),(2.76,.3*bright,9),(5.4,.16*bright,15),(8.9,.07*bright,24)))*.5)
def pop(f=520,d=.09):
    t=T(d);return fin(np.sin(phs(f*(1+1.5*t/d)))*np.exp(-t*38)+.12*flt(rg.standard_normal(len(t)),3000)*np.exp(-t*300),.001)
def boom(l,d=1.5):
    t=T(d);p=l/10;x=np.sin(phs(34+30*(1-p)+(90+60*p)*np.exp(-t*16)))*np.exp(-t*(6-3.6*p));return fin(np.tanh(1.8*x)+.35*p*flt(rg.standard_normal(len(t)),60,900)*np.exp(-t*9),.001,.1)
def formant(f0,env,F,nz=.02):
    x=np.zeros(len(f0));ph=phs(f0);
    for k in range(1,48):
        fk=f0*k;ok=fk<11000
        if not ok.any(): break
        a=sum(g/(1+((fk-c)/w)**2) for c,w,g in F);x+=ok*a*np.sin(ph*k)/k**.35
    x/=np.abs(x).max()+1e-9;n=flt(rg.standard_normal(len(f0)),1500,7000);return fin((x+nz*n)*env,.008,.04)
def voice(kind,l,gross=0):
    p=(l-1)/9
    if kind=="miau":
        d=.34+.5*p+.7*gross;t=T(d);u=t/d;f=(760*(150/760)**p)*(.82+.42*np.sin(np.pi*np.clip(u*1.15,0,1))**1.2-.16*u)*(1+.012*np.sin(2*np.pi*(6+5*p)*t)*(u>.3))
        o=np.sin(np.pi*np.clip(u*1.05,0,1))**.8;s=1.25-.5*p;F=[((330+620*o)*s,120+60*p,1),((2200-1150*u)*s,260,.5),((3300-500*u)*s,380,.16)]
        x=formant(f,np.sin(np.pi*u)**.55*(1-.25*u),F,.03)
        if p>.65: x=np.tanh(x*(1+2.5*p)*(1+.45*np.sin(2*np.pi*27*t)))*.85   # Knurren
        return x
    if kind=="boing":
        d=.38+.45*p+.5*gross;t=T(d);f0=430*(85/430)**p;f=f0*(1+.55*np.exp(-t*5/d*.5)*np.sin(2*np.pi*(15-7*p)*t)*np.minimum(1,t*30)+.5*np.exp(-t*18))
        a=phs(f);return fin((np.sin(a)+.45*np.sin(2*a+1)+.3*np.sin(3*a)+.16*np.sin(5*a))*np.exp(-t*4.2/d)*.62,.002,.05)
    if kind=="space":
        d=.5+1.0*p+.6*gross;t=T(d);n=rg.standard_normal(len(t));w=flt(n,160,1500)*np.exp(-t*5/d)*.55+flt(n,2600,6000)*np.exp(-t*14/d)*.08
        f=mf(ROOT+24-int(14*p))*(1+2.6*np.exp(-t*9));z=np.sin(phs(f)+2.2*np.exp(-t*5)*np.sin(phs(f*1.5)))*np.exp(-t*4/d)
        sh=sum(np.sin(2*np.pi*mf(ROOT+48+c)*t*(1+.001*i))*np.exp(-t*5)*(.5+.5*np.sin(2*np.pi*(7+i)*t)) for i,c in enumerate((0,7,12,15)))*.09;return fin(w+.6*z+sh,.004,.06)
    if kind=="wasser":
        d=.55+.9*p+.6*gross;t=T(d);x=np.zeros(len(t))
        for i in range(5+int(7*p)):
            s=rg.uniform(0,d*.55);L=rg.uniform(.05,.13)*(1+p);q=T(L);f=rg.uniform(330,1000)*(1-.6*p);b=np.sin(phs(f*(1+1.3*(q/L)**2)))*np.sin(np.pi*q/L)**.7*np.exp(-q*9);i0=int(s*SR);b=b[:len(x)-i0];x[i0:i0+len(b)]+=b*.55
        pl=np.sin(phs(170*(1-.45*p)*(1+3*np.exp(-t*45))))*np.exp(-t*12);x+=pl*.8
        if p>.6: u=t/d;f=(300-170*p)*(1+.45*np.sin(np.pi*u*1.6));x+=formant(f,np.sin(np.pi*u)**.8,[(420,160,1),(900,220,.4)],0)*.75   # Walgesang
        return fin(x,.003,.06)
    if kind=="mampf":
        d=.36+.45*p+.5*gross;t=T(d);x=np.zeros(len(t))
        for k in range(2+int(2*p)):
            s0=k*.115*(1+.4*p)
            for _ in range(26):
                s=s0+abs(rg.normal(0,.016));q=T(rg.uniform(.004,.016));fq=rg.uniform(900,4200)*(1-.45*p);g=(.55*rg.standard_normal(len(q))+1.1*np.sin(2*np.pi*fq*q))*np.exp(-q*300);i0=int(s*SR)
                if i0+len(g)<len(x): x[i0:i0+len(g)]+=g*rg.uniform(.3,1)
        x=flt(x,500-250*p,6800-2800*p);x/=np.abs(x).max()+1e-9
        u=t/d;f=(330*(95/330)**p)*(1.25-.45*u);o=np.abs(np.sin(np.pi*u*2));sq=np.sin(phs(260*(1-.4*p)*(1+1.8*np.abs(np.sin(2*np.pi*5*t)))))*np.exp(-t*9)*.35;x=x*1.25+sq;v=formant(f,np.sin(np.pi*u)**.5*(.35+.65*o),[(300+480*o,120,1),(1150,220,.45),(2500,300,.15)],0);return fin(x*.8+v*.65,.002,.05)
    if kind=="kristall":
        d=.7+1.0*p+.5*gross;t=T(d);f=mf(ROOT+48-int(26*p));x=sum(a*np.sin(2*np.pi*f*r*t*(1+.0006*i)+i)*np.exp(-t*q/(.6+p)) for i,(r,a,q) in enumerate(((1,1,4),(1.5,.35,5),(2.32,.5,7),(3.9,.3,10),(5.1,.2,14))))*.34
        n=flt(rg.standard_normal(len(t)),3500,9000)*np.exp(-t*60)*.35
        for i in range(4+int(8*p)):
            i0=int((.03+.045*i)*SR);q=T(.35);g=np.sin(2*np.pi*mf(ROOT+60+PENT[i%5]+12*(i//5%2))*q)*np.exp(-q*14)*.13;g=g[:max(0,len(x)-i0)];x[i0:i0+len(g)]+=g
        return fin(x+n,.001,.08)
    if kind=="robo":
        d=.34+.6*p+.6*gross;t=T(d);f0=mf(ROOT+31-int(26*p));st=np.floor(t/(d/6)).astype(int);f=f0*np.array([1,1.5,1.2,2,1.5,1])[np.minimum(st,5)]*(1+.35*np.exp(-t*14))
        a=phs(f);x=np.tanh(2.2*(np.sin(a+2.4*np.exp(-t*3)*np.sin(a*2))+.4*np.sign(np.sin(a*.5))))*np.exp(-t*3/d);h=max(1,int(3+5*p));x=np.repeat(x[::h],h)[:len(t)]
        sv=np.sin(phs(180+700*(t/d)**2*(1-.5*p)))*np.exp(-((t/d-.7)/.2)**2)*.25;return fin(.55*x+sv+.3*flt(rg.standard_normal(len(t)),1500,6000)*np.exp(-t*70),.002,.05)
    if kind=="monster":
        d=.42+.85*p+.8*gross;t=T(d);u=t/d;f=(300*(52/300)**p)*(.8+.5*np.sin(np.pi*np.clip(u*1.2,0,1))-.25*u)*(1+.05*np.sin(2*np.pi*(21+9*p)*t)+.03*flt(rg.standard_normal(len(t)),None,40)*6)
        o=np.sin(np.pi*np.clip(u*1.1,0,1));x=formant(f,np.sin(np.pi*u)**.5,[((300+420*o)*(1.3-.5*p),140,1),((1250-350*u)*(1.25-.4*p),240,.55),(2500,420,.18)],.12)
        x=np.tanh(x*(1.6+3*p)*(1+.5*np.sin(2*np.pi*(24+6*p)*t)));return fin(x*.8+.28*p*flt(rg.standard_normal(len(t)),150,1400)*np.sin(np.pi*u)**.7,.006,.08)
    if kind=="wuff":
        d=.30+.22*p;z=1+(l%2==0)+gross;x=np.zeros(int((d*z+.05)*SR));t=T(d);u=t/d
        for k in range(z):
            f=(620*(120/620)**p)*(.75+.75*np.sin(np.pi*np.clip(u*1.5,0,1))**1.5-.35*u)*(1+.04*k);v=formant(f,np.exp(-((u-.22)/.24)**2)*np.minimum(1,t*120),[((480+560*np.sin(np.pi*np.clip(u*1.4,0,1)))*(1.2-.45*p),150,1),((1500-300*u)*(1.2-.35*p),260,.6),(2900,450,.2)],.14);i0=int(k*(d*.95)*SR);x[i0:i0+len(v)]+=np.tanh(v*(1.4+1.6*p))*.9
        return fin(x,.003,.05)
pan=lambda e:float(np.clip((e["x"]-540)/620,-.8,.8))
last=-1
for e in ev:
    t,l=e["t"],e.get("l",1)
    if e["k"]=="drop": put(pop(620 if not e["last"] else 300,.09 if not e["last"] else .25),t,.22 if not e["last"] else .8,pan(e),"fx",.1 if not e["last"] else .8)
    elif e["k"]=="bounce" and t-last>.05: last=t;put(pop(150+250/l,.05),t,min(.16,e["v"]/9000),pan(e))
V=TH["vox"];nk=0
for e in ev:
    if e["k"]!="merge": continue
    t,l=e["t"],e["l"];p=(l-1)/9;casc=t>tS
    if casc: nt=ROOT+24+[0,3,7,10,12,15,19,22,24][min(l-2,8)]
    else: nt=ROOT+36-12*(l>6)+ak(t)[(l*3+nk)%4]
    nk+=1
    put(bell(nt,.7+.9*p,1.1-.4*p),t,(.17+.12*p)*(1.6 if casc else 1),pan(e),"fx",.35)
    if l>=4 or not casc: put(pop(330-22*l,.10+.05*p),t,.30,pan(e))
    vo=flt(voice(V,l),None,5200-1500*p if V not in('mampf','kristall') else 9000);r_=1+.06*np.sin(nk*2.4);vo=np.interp(np.arange(0,len(vo),r_),np.arange(len(vo)),vo)
    put(vo,t+.012,{'mampf':1.35,'boing':1.1,'wasser':1.2,'space':1.25,'kristall':1.3,'robo':.85,'monster':1.05,'wuff':1.05}.get(V,1)*(.27+.33*p**1.1)*(1.05 if casc else 1),pan(e)*.7,"fx",.22+.2*p)
    if l>=5: put(boom(l),t,.18+.5*p*p,0,"fx",.12);duck(t,.4+.5*p,.55)
# ---- Spannung: Musik weg, Herzschlag, Riser
put(boom(8,1.8),tS,.5,0,"fx",.7)
q=tS+.25
while q<tS+2.15:
    for o,g in((0,.75),(.17,.5)):
        t=T(.24);put(fin(np.sin(phs(44+46*np.exp(-t*30)))*np.exp(-t*15)),q+o,g)
    q+=.74
d=tF-tS-.05;t=T(d);u=t/d;rn=rg.standard_normal(len(t));ris=np.zeros(len(t));H=12
for k in range(H): w=np.clip(1-np.abs(u*(H-1)-k),0,1);ris+=flt(rn,250*1.33**k,500*1.33**k)*w
ton=sum(saw(1,np.cumsum(mf(ROOT+12+c)*2**(u*1.0))/SR,(-10,10)) for c in(0,7))/2
put(fin(ris*.5*u**1.7+flt(ton,200,4200)*.20*u**2.2,.05,.01),tS,.55,0,"fx",.3)
# ---- Finale
put(boom(10,2.8),tF,1.0,0,"fx",.5);duck(tF,.9,.5)
t=T(2.4);put(fin(flt(rg.standard_normal(len(t)),3000)*np.exp(-t*2.3)),tF,.28,0,"fx",.5)
fv=voice(V,10,1);put(fv,tF+.16,.72,-.25,"fx",.6);put(np.interp(np.arange(0,len(fv),.94),np.arange(len(fv)),fv),tF+.18,.5,.3,"fx",.5);i=int((tF+.1)*SR);m=min(int(1.5*SR),N-i);side[i:i+m]*=np.interp(np.arange(m)/SR,[0,.1,1.0,1.5],[.4,.4,.55,1])
g0=tF+.02
for b in range(int((DUR-g0)/B)+1):
    t0=g0+b*B
    if t0>D["dauer"]-.9: break
    c=CH[[0,1,2,3][(b//2)%4]]
    put(K,t0,.62,b="musik");duck(t0,.6)
    if b%2: put(CL,t0,.3,0,"musik",.3)
    put(HO,t0+B/2,.14,.2,"musik")
    if b%2==0:
        tt=T(B*2);x=sum(saw(mf(ROOT+24+k),tt,(-14,-6,0,7,13)) for k in c+(c[0]+12,))/5;put(fin(flt(x,180,6500)*np.exp(-tt*.5),.005,.05),t0,.42,0,"musik",.35);put(bass(ROOT-12+c[0],B*1.9),t0,.4,0,"musik")
    for q in range(4): put(bell(ROOT+36+(c+(c[0]+12,))[(b*4+q)*3%5],.5,1),t0+q*B/4,.10,.6*(-1)**q,"musik",.4)
for i,c in enumerate((0,3,7,12,15,19,24)): put(bell(ROOT+36+c,1.6),tF+.45+i*.06,.13,(i-3)/5,"fx",.5)
t=T(1.6);put(fin(sum(saw(mf(ROOT+12+c),t,(-8,0,8)) for c in(0,3,7,12))/4*np.exp(-t*2.6),.004,.2),D["dauer"]-.85,.32,0,"musik",.6)
# ---- Hall + Mischung
ht=T(1.9);ir=np.stack([flt(rg.standard_normal(len(ht)),250,7000)*np.exp(-ht*3.6) for _ in(0,1)],1);ir/=np.sqrt((ir**2).sum(0))
wet=np.stack([fftconvolve(bus["hall"][:,c],ir[:,c])[:N] for c in(0,1)],1)
env=flt(np.abs(bus["fx"]).max(1),None,14);thr=.16;cg=np.where(env>thr,(thr/np.maximum(env,1e-6))**.45,1)[:,None]
fx=bus["fx"]*cg*1.22;fx=np.stack([fx[:,c]-.35*flt(fx[:,c],2600,6500) for c in(0,1)],1)
mu=np.stack([bus["musik"][:,c]-.4*flt(bus["musik"][:,c],220,520) for c in(0,1)],1);bus["musik"]=mu;bus["fx"]=fx
e_=lambda x,a,b:20*np.log10(np.sqrt((x[int(a*SR):int(b*SR)]**2).mean())+1e-9)
print(TH["id"],"Effekte gegen Musik dB: Aufbau %.1f, kurz vor Spannung %.1f, Finale %.1f"%tuple(e_(fx,a,b)-e_(mu*side[:,None]*.66,a,b) for a,b in((15,35),(tS-12,tS),(tF,tF+2))))
mix=bus["musik"]*side[:,None]*.66+bus["fx"]+wet*.55*(.5+.5*side[:,None])
mix=np.stack([flt(mix[:,c],28) for c in(0,1)],1);mix=np.tanh(mix*1.05)*.92
f=int(.5*SR);mix[-f:]*=np.linspace(1,0,f)[:,None]
assert np.isfinite(mix).all();wavfile.write(sys.argv[2],SR,(mix*32767).astype(np.int16))
r=lambda a,b:20*np.log10(np.sqrt((mix[int(a*SR):int(b*SR)]**2).mean())+1e-9)
print(TH["id"],"Ton RMS dB  Start %.1f  Mitte %.1f  vor Spannung %.1f  Spannung %.1f  Finale %.1f | uebersteuert %.2f%%"%(r(0,5),r(25,35),r(tS-8,tS),r(tS+.3,tS+2),r(tF,tF+4),100*(np.abs(mix)>.9).mean()))
