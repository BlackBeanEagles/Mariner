'use strict';

const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(el=>[el.id,el]));
let current = null, result = null, ready = false, busy = false, frameIndex = 0;
const confidence = () => Number(ui.confidence.value)/100;

function notice(message='') {
  ui.message.hidden = !message;
  ui.message.textContent = message;
}

function controls() {
  ui.percent.textContent = ui.confidence.value+'%';
  ui.confidence.style.setProperty('--fill', (ui.confidence.value-1)/99*100+'%');
  ui.confidence.disabled = busy;
  ui.run.disabled = !ready || !current || busy;
  ui.run.querySelector('span').textContent = busy ? 'Processing…' : result ? 'Run again' : 'Run detection';
  ui.loading.hidden = !busy;
  ui.clear.disabled = busy;
  ui.browse.disabled = busy;
}

async function health() {
  try {
    const response = await fetch('/health',{cache:'no-store',signal:AbortSignal.timeout(6000)});
    const data = await response.json();
    ready = response.ok && data.ready;
    ui.health.title = data.model+' · v'+data.version+' · '+data.provider;
  } catch { ready = false; }
  ui.health.textContent = ready ? 'Model ready' : 'Model offline';
  ui.health.classList.toggle('online',ready);
  controls();
}

function reset() {
  if (busy) return;
  ui.screen.replaceChildren();
  for (const url of [current?.url,result?.url,result?.jsonURL]) if (url) URL.revokeObjectURL(url);
  current = result = null;
  ui.viewer.hidden = ui.actions.hidden = ui.result.hidden = ui.compare.hidden = ui.count.hidden = true;
  ui.drop.hidden = ui.empty.hidden = false;
  ui.json.textContent = '';
  ui.rows.replaceChildren();
  ui.file.value = '';
  notice();
  controls();
}

function select(file) {
  if (!file || busy) return;
  const isVideo = /\.(mp4|mov|avi|mkv|webm)$/i.test(file.name) || file.type.startsWith('video/');
  const image = /\.(jpe?g|png|webp)$/i.test(file.name) || /^image\/(jpeg|png|webp)$/.test(file.type);
  if (!isVideo && !image) return notice('Choose a JPEG, PNG, WebP, MP4, MOV, AVI, MKV or WebM file.');
  if (!file.size) return notice('This file is empty. Choose another file.');
  if (file.size > (isVideo ? 100 : 16)*1024**2) return notice('This file exceeds the '+(isVideo ? 100 : 16)+' MiB limit.');
  reset();
  current = {file,isVideo,url:URL.createObjectURL(file)};
  ui.filename.textContent = ui.filename.title = file.name;
  ui.drop.hidden = true;
  ui.viewer.hidden = false;
  preview(false);
  controls();
}

function preview(marked) {
  const old = ui.screen.firstElementChild;
  const time = old?.currentTime || 0;
  old?.pause?.();
  const media = document.createElement(current.isVideo?'video':'img');
  ui.original.setAttribute('aria-pressed',String(!marked));
  ui.marked.setAttribute('aria-pressed',String(marked));
  ui.screen.replaceChildren(media);
  if (current.isVideo) {
    media.controls = media.playsInline = true;
    media.preload = 'auto';
    media.onloadedmetadata = () => {
      if (!media.isConnected) return;
      if (!marked && !result && Number.isFinite(media.duration) && media.duration>20.001) {
        reset();
        notice('Video must be at most 20 seconds. Choose a shorter clip.');
        return;
      }
      if (time) media.currentTime = Math.min(time,media.duration);
    };
    const sync = t => {
      if (result && media.isConnected) showFrame(Math.floor(t*result.data.fps+0.0001));
    };
    media.onseeked = () => sync(media.currentTime);
    media.ontimeupdate = () => sync(media.currentTime);
    if (media.requestVideoFrameCallback) {
      const update = (_,info) => {
        if (!media.isConnected) return;
        sync(info.mediaTime);
        media.requestVideoFrameCallback(update);
      };
      media.requestVideoFrameCallback(update);
    }
  } else media.alt = marked ? 'Annotated detection result' : 'Selected image';
  media.onerror = () => {
    if (!media.isConnected) return;
    if (current.isVideo && !marked) {
      ui.screen.textContent = 'No browser preview. Run detection to convert this clip to MP4.';
    } else if (!marked) {
      reset();
      notice('This image cannot be read. Choose another file.');
    } else notice('Preview unavailable. Download the result to view it locally.');
  };
  media.src = marked ? result.url : current.url;
}

function showFrame(index,force=false) {
  const data = result.data;
  const video = current.isVideo;
  const i = video ? Math.max(0,Math.min(data.frame_count-1,index)) : 0;
  if (!force && i===frameIndex) return;
  frameIndex=i;
  const boxes = video ? data.frames[i].boxes : data;
  ui.frame.value = i;
  if (video) ui.frameNo.textContent = (i+1)+' / '+data.frame_count;
  ui.count.hidden = false;
  ui.count.textContent = boxes.length;
  ui.rows.replaceChildren();
  ui.none.hidden = !!boxes.length;
  ui.boxes.querySelector('table').hidden = !boxes.length;
  boxes.forEach((b,j)=>{
    const row = ui.rows.insertRow();
    const values = ['#'+(j+1),(100*b.score).toFixed(1)+'%',...[b.x1,b.y1,b.x2,b.y2].map(n=>n.toFixed(1))];
    values.forEach(v=>row.insertCell().textContent=v);
  });
  if (!ui.json.hidden) ui.json.textContent = JSON.stringify(video?data.frames[i]:data,null,2);
}

function tab(json) {
  ui.tableTab.setAttribute('aria-pressed',String(!json));
  ui.jsonTab.setAttribute('aria-pressed',String(json));
  ui.boxes.hidden = json;
  ui.json.hidden = !json;
  if (result) showFrame(frameIndex,true);
}

function present(data,url,threshold) {
  if (result) {
    URL.revokeObjectURL(result.url);
    URL.revokeObjectURL(result.jsonURL);
  }
  const jsonURL=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  result={data,url,jsonURL};
  const video=current.isVideo;
  const stem=current.file.name.replace(/\.[^.]+$/,'')+'-mariner';
  ui.mediaDownload.href=url;
  ui.mediaDownload.download=stem+(video?'.mp4':'.jpg');
  ui.mediaDownload.querySelector('span').textContent=video?'Annotated video':'Annotated image';
  ui.jsonDownload.href=jsonURL;
  ui.jsonDownload.download=stem+'.json';
  ui.actions.hidden=ui.result.hidden=ui.compare.hidden=false;
  ui.empty.hidden=true;
  ui.framebar.hidden=!video;
  frameIndex=0;
  let info='';
  if (video) {
    ui.frame.max=data.frame_count-1;
    const hits=data.frames.filter(f=>f.boxes.length).length;
    info=hits+' of '+data.frame_count+' frames with detections';
  } else info=data.length+' obstacle'+(data.length===1?'':'s')+' detected';
  ui.summary.textContent=info+' · '+threshold+'% threshold';
  preview(true);
  tab(false);
}

async function detect() {
  if (!current || busy || !ready) return;
  busy=true;
  controls();
  notice();
  ui.screen.firstElementChild?.pause?.();
  const video=current.isVideo;
  const threshold=ui.confidence.value;
  const form=new FormData();
  form.append('file',current.file);
  ui.activity.textContent=video?'Processing every frame…':'Detecting obstacles…';
  try {
    const response=await fetch((video?'/detect/video':'/detect')+'?confidence='+confidence(),{method:'POST',body:form});
    const data=await response.json();
    if (!response.ok) throw new Error(typeof data.detail==='string'?data.detail:'The file could not be processed.');
    const path=video?data.annotated_video_url:response.headers.get('X-Annotated-URL');
    if (!path || !path.startsWith('/artifacts/')) throw new Error('Missing annotated file. Run detection again.');
    const artifact=await fetch(path);
    if (!artifact.ok) throw new Error('Could not retrieve the annotated file. Run detection again.');
    present(data,URL.createObjectURL(await artifact.blob()),threshold);
  } catch(error) {
    notice((error instanceof TypeError ? 'Service unreachable. Check the local server.' : error.message)+(result?' Previous results are still displayed.':''));
    health();
  } finally { busy=false; controls(); }
}

ui.confidence.oninput=controls;
ui.run.onclick=detect;
ui.drop.onclick=()=>{if (!busy) ui.file.click()};
ui.file.onchange=()=>{select(ui.file.files[0]);ui.file.value=''};
ui.clear.onclick=()=>{reset();ui.browse.focus()};
ui.original.onclick=()=>preview(false);
ui.marked.onclick=()=>preview(true);
ui.tableTab.onclick=()=>tab(false);
ui.jsonTab.onclick=()=>tab(true);
ui.frame.oninput=()=>{
  const i=Number(ui.frame.value);
  const player=ui.screen.querySelector('video');
  if(player){player.pause();player.currentTime=(i+.1)/result.data.fps;}
  showFrame(i,true);
};
for (const name of ['dragover','drop']) window.addEventListener(name,e=>e.preventDefault());
ui.stage.ondragover=e=>{e.preventDefault();if(!busy)ui.stage.classList.add('drag')};
ui.stage.ondragleave=e=>{if(!ui.stage.contains(e.relatedTarget))ui.stage.classList.remove('drag')};
ui.stage.ondrop=e=>{
  e.preventDefault();
  ui.stage.classList.remove('drag');
  if(e.dataTransfer.files.length!==1) return notice('Drop one file at a time.');
  select(e.dataTransfer.files[0]);
};
health();
setInterval(health,15000);

