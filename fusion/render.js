// node render.js <sim.json> <bild-ohne-ton.mp4> [--frames 1,2,3]   zeichnet 60 Bilder je Sekunde, verteilt auf vier Browser
const fs=require('fs'),path=require('path'),{spawn,execFileSync}=require('child_process'),{chromium}=require('playwright');
const d=fs.readFileSync(process.argv[2],'utf8'),D=JSON.parse(d),out=process.argv[3],W=+process.env.FUSION_KERNE||Math.min(4,require('os').cpus().length);
const u=(p,m='image/webp')=>`data:${m};base64,`+fs.readFileSync(p).toString('base64');
const imgs=D.th.bilder.map(p=>u(p)),bg=u(D.th.hintergrund),cols=D.th.bildfarben,font=u(`${__dirname}/../assets/fonts/Inter-Black.otf`,'font/otf');
async function page(){const b=await chromium.launch(),p=await b.newPage();p.on('pageerror',e=>{console.error(e);process.exit(1)});await p.goto('file://'+__dirname+'/page.html');await p.evaluate(([a,b,c,e,g])=>init(a,b,c,e,g),[D,imgs,bg,cols,font]);return[b,p]}
(async()=>{const n=D.frames.length;
 if(process.argv[4]==='--frames'){const[b,p]=await page();for(const t of process.argv[5].split(',')){const f=Math.min(n-1,Math.round(t*60));fs.writeFileSync(`${out}_${t}.jpg`,Buffer.from(await p.evaluate(f=>shot(f),f),'base64'))}
  const t0=Date.now();for(let i=0;i<30;i++)await p.evaluate(f=>shot(f),1500+i);console.log('ms/Bild',(Date.now()-t0)/30);await b.close();return}
 const t0=Date.now(),parts=[];await Promise.all([...Array(W).keys()].map(async w=>{const a=Math.floor(n*w/W),e=Math.floor(n*(w+1)/W),f=`${out}.${w}.mp4`;parts[w]=f;const[b,p]=await page();
  const ff=spawn('ffmpeg',['-y','-loglevel','error','-f','image2pipe','-framerate','60','-c:v','mjpeg','-i','-','-c:v','libx264','-preset','faster','-crf','20','-maxrate','5M','-bufsize','10M','-g','120','-pix_fmt','yuv420p','-vf','scale=out_color_matrix=bt709:out_range=tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-threads','1',f],{stdio:['pipe','inherit','inherit']});const done=new Promise((r,j)=>ff.on('close',c=>c?j(Error('ffmpeg '+c)):r()));
  for(let i=a;i<e;i++){const s=await p.evaluate(f=>shot(f),i);if(!ff.stdin.write(Buffer.from(s,'base64')))await new Promise(r=>ff.stdin.once('drain',r))}ff.stdin.end();await done;await b.close()}));
 fs.writeFileSync(out+'.txt',parts.map(p=>`file '${path.resolve(p)}'`).join('\n'));execFileSync('ffmpeg',['-y','-loglevel','error','-f','concat','-safe','0','-i',out+'.txt','-c','copy',out]);for(const p of[...parts,out+'.txt'])fs.unlinkSync(p);console.log(D.th.id,'Bild fertig',Math.round((Date.now()-t0)/1000),'s')})().catch(e=>{console.error(e);process.exit(1)});
