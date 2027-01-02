// Physik. node sim.js <auftrag.json> <seed> [ausgabe.json] [takt]   (Auftrag: schreibt autopilot/fusion.py)
// 511 Einheiten fallen -> je ein Objekt der Stufen 1-9 bleibt, dann loest das letzte kleinste die Kettenreaktion bis Stufe 10 aus.
const fs=require('fs');const th=JSON.parse(fs.readFileSync(process.argv[2]));
const seed=+process.argv[3]||1,out=process.argv[4],takt=+process.argv[5]||.5;let s=seed*7919+1;
const rnd=()=>{s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
const N=10,CX=540,CY=850,nS=th.form,RO=nS?500:440,R=nS?RO*Math.cos(Math.PI/nS):440,sc=R/440,FPS=60,SUB=8,dt=1/FPS/SUB;
const rad=l=>32*sc*Math.pow(290/32,(l-1)/(N-1)),mode=th.grav,G=mode==='down'?1900:mode==='center'?1500:800,DR=mode==='wasser'?2:.9;
let cats=[],ev=[],frames=[],rot=[],id=0,left=2**(N-1)-1,next=.5,phase='drop',T=0,endAt=1e9,n=0,ang=0,sus=0,pend=0,tSet=0,blk=0;
function add(l,x,y,vx,vy,r0){const c={id:id++,l,x,y,vx,vy,r:r0||rad(l)*.4,a:(rnd()-.5)*.6,w:0,b:T};cats.push(c);return c}
function step(){
  const casc=phase==='cascade';ang+=th.dreh*dt;
  for(const c of cats){c.r+=(rad(c.l)-c.r)*Math.min(1,dt*16);c.pair=null;
    if(mode==='center'){const dx=CX-c.x,dy=CY-c.y,d=Math.hypot(dx,dy)||1,g=G*Math.min(1,d/90);c.vx+=(dx/d*g-dy*.9)*dt;c.vy+=(dy/d*g+dx*.9)*dt}
    else c.vy+=G*dt;
    if(mode==='wasser'){c.vx+=Math.sin(T*1.1+c.y/160)*700*dt;c.vy+=Math.cos(T*.8+c.x/140)*260*dt}}
  for(let i=0;i<cats.length;i++)for(let j=i+1;j<cats.length;j++){const a=cats[i],b=cats[j];if(a.l!==b.l)continue;
    const dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy)||1,age=T-Math.max(a.b,b.b);
    const f=(casc?7000:phase==='settle'||blk>.35?3000:420)*Math.min(1+age*(casc?2:.8),6)*dt;
    if(casc||age>(phase==='settle'?1.2:blk>.35?.5:3.5)){a.pair=b;b.pair=a}
    a.vx+=dx/d*f;a.vy+=dy/d*f;b.vx-=dx/d*f;b.vy-=dy/d*f}
  for(const c of cats){const k=1-dt*(casc?2.5:DR);c.vx*=k;c.vy*=k;c.px=c.x;c.py=c.y;c.x+=c.vx*dt;c.y+=c.vy*dt}
  for(let it=0;it<4;it++){
    for(let i=0;i<cats.length;i++)for(let j=i+1;j<cats.length;j++){const a=cats[i],b=cats[j];
      if(a.l!==b.l&&(a.pair||b.pair))continue;
      const dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy)||.01,o=a.r+b.r-d;if(o<=0)continue;
      if(a.l===b.l&&T-Math.max(a.b,b.b)>(casc?.34:.16)){a.hit=b;continue}
      const ma=a.r*a.r,mb=b.r*b.r,q=o*.8/(ma+mb)/d;a.x-=dx*q*mb;a.y-=dy*q*mb;b.x+=dx*q*ma;b.y+=dy*q*ma}
    for(const c of cats){
      const W=[];if(!nS){const dx=c.x-CX,dy=c.y-CY,d=Math.hypot(dx,dy)||1;W.push([dx/d,dy/d])}
      else for(let k=0;k<nS;k++){const q=ang+(k+.5)*2*Math.PI/nS;W.push([Math.cos(q),Math.sin(q)])}
      for(const[nx,ny]of W){const o=(c.x-CX)*nx+(c.y-CY)*ny-(R-9-c.r);if(o<=0)continue;c.x-=nx*o;c.y-=ny*o;
        if(it===0){if(th.dreh){c.x-=(c.y-CY)*th.dreh*dt*.8;c.y+=(c.x-CX)*th.dreh*dt*.8}
          const v=c.vx*nx+c.vy*ny;if(v>260&&T-(c.lb||-1)>.12){c.lb=T;ev.push({t:T,k:'bounce',l:c.l,v,x:c.x,y:c.y})}if(v>120)c.wall=[nx,ny,v]}}}}
  for(const c of cats){let vx=(c.x-c.px)/dt,vy=(c.y-c.py)/dt;const sp=Math.hypot(vx,vy),M=2600;if(sp>M){vx*=M/sp;vy*=M/sp}
    if(c.wall){vx-=c.wall[0]*c.wall[2]*.35;vy-=c.wall[1]*c.wall[2]*.35;c.wall=null}
    c.vx=vx;c.vy=vy;c.w+=((vx/c.r)*.5-c.w)*dt*6;c.w-=Math.sin(c.a)*dt*14;c.a+=c.w*dt}
  for(const c of cats)if(c.hit&&!c.dead&&!c.hit.dead){const b=c.hit;c.dead=b.dead=1;
    const m=add(c.l+1,(c.x+b.x)/2,(c.y+b.y)/2,(c.vx+b.vx)/2,(c.vy+b.vy)/2-(mode==='down'?120:0),c.r*1.05);m.a=(c.a+b.a)/2;
    ev.push({t:T,k:'merge',l:c.l+1,x:m.x,y:m.y})}
  for(const c of cats)c.hit=null;cats=cats.filter(c=>!c.dead)}
function spawn(l,last){const r=rad(l);let x,y,vx,vy;
  if(mode==='center'){const q=last?-Math.PI/2:T*2.1,d=R-r-16;x=CX+Math.cos(q)*d;y=CY+Math.sin(q)*d;vx=-Math.sin(q)*650;vy=Math.cos(q)*650}
  else{x=last?CX+20:CX+Math.sin(T*1.7)*170+(rnd()-.5)*50;y=CY-R+r+(last?20:70);vx=(rnd()-.5)*300;vy=last?0:200}
  if(!last&&!cats.every(c=>Math.hypot(c.x-x,c.y-y)>c.r+r*.7))return false;
  add(l,x,y,vx,vy);ev.push({t:T,k:'drop',l,x,y,last:last?1:0});n++;return true}
for(let i=0;i<14;i++){const l=1+(i*7%5>2?1:0)+(i%7===3?2:0),q=i*2.4,d=R*.82*Math.sqrt((i+.5)/14);const c=add(l,CX+Math.cos(q)*d,CY+Math.sin(q)*d-40,(rnd()-.5)*500,-300-rnd()*300,rad(l));c.b=-1;left-=2**(l-1);n++}
while(T<endAt&&T<110){
  if(phase==='drop'&&T>=next){const full=2**(N-1)-1,p=1-left/full;
    const w=p<.06?[1,.4,0,0,0,0]:p<.3?[.7,1,.9,.5,0,0]:[.4,.7,1,1,.7,.3];
    let l=pend;if(!l){l=1;let u=rnd()*w.reduce((a,b)=>a+b);for(;l<6&&(u-=w[l-1])>0;l++);while(2**(l-1)>left)l--;pend=l}
    if(!spawn(l))blk+=1/FPS;else{pend=0;blk=0;left-=2**(l-1);next=T+takt-.2*p}
    if(!left){phase='settle';tSet=T}}
  if(phase==='settle'&&cats.length===N-1){if(!sus){sus=T;ev.push({t:T,k:'suspense'})}
    if(T-sus>2.2){spawn(1,true);phase='cascade'}}
  for(let k=0;k<SUB;k++){step();T+=dt}
  if(phase==='cascade'&&cats.length===1&&endAt>1e8){ev.push({t:T,k:'final'});endAt=T+5}
  rot.push(+ang.toFixed(4));
  frames.push(cats.map(c=>[c.id,c.l,+c.x.toFixed(1),+c.y.toFixed(1),+c.r.toFixed(1),+c.a.toFixed(3),+c.b.toFixed(3)]))}
const mv=ev.filter(e=>e.k==='merge'||e.k==='drop').map(e=>e.t).filter(t=>t<sus);let gap=0;for(let i=1;i<mv.length;i++)gap=Math.max(gap,mv[i]-mv[i-1]);
const f=ev.find(e=>e.k==='final'),o={thema:th.id,seed,takt,pause:+gap.toFixed(1),drops:n,setzt:+tSet.toFixed(1),dauer:+T.toFixed(1),suspense:+sus.toFixed(1),final:f?+f.t.toFixed(1):null,ok:!!f&&cats.length===1&&cats[0].l===N&&T>=63&&T<=78&&gap<2.2};
console.log(JSON.stringify(o));
if(out)fs.writeFileSync(out,JSON.stringify({th,CX,CY,R,RO,ev,frames,rot,dauer:T,rad:[...Array(N+1).keys()].map(l=>l?rad(l):0)}));
