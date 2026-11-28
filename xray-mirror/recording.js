// All encoding happens locally. A fixed canvas size keeps the clip orientation
// stable even if the phone rotates while the recorder is running.
export function setupRecording({button, format, status, download, preview, draw}) {
  let session = null;
  let savedUrl = null;
  const supported = typeof MediaRecorder !== 'undefined' && typeof HTMLCanvasElement.prototype.captureStream === 'function';
  if (!supported) status.textContent = 'Este navegador no admite la grabación del espejo.';
  function orientation() {
    if (session) return session.orientation;
    if (format.value !== 'auto') return format.value;
    return matchMedia('(orientation: portrait)').matches ? 'portrait' : 'landscape';
  }
  function stop() {
    if (session?.recorder.state === 'recording') {
      button.disabled = true;
      status.textContent = 'Preparando el video…';
      session.recorder.stop();
    }
  }
  function start() {
    let stream;
    try {
      const portrait = orientation() === 'portrait';
      const canvas = document.createElement('canvas');
      canvas.width = portrait ? 720 : 1280;
      canvas.height = portrait ? 1280 : 720;
      const ctx = canvas.getContext('2d', {alpha:false});
      draw(ctx,portrait,true);
      stream = canvas.captureStream(30);
      const mimeType = ['video/mp4','video/webm;codecs=vp9','video/webm;codecs=vp8','video/webm']
        .find(type=>MediaRecorder.isTypeSupported(type));
      const recorder = new MediaRecorder(stream, mimeType ? {mimeType,videoBitsPerSecond:4500000} : undefined);
      const chunks = [];
      const current = {ctx, portrait, orientation:portrait?'portrait':'landscape',recorder,started:performance.now(),last:0};
      recorder.ondataavailable = ({data}) => { if (data.size) chunks.push(data); };
      recorder.onerror = () => {current.failed=true;stop();};
      recorder.onstop = () => {
        stream.getTracks().forEach(track=>track.stop());
        session = null;
        button.textContent = 'Grabar';
        button.classList.remove('active');
        format.disabled = false;
        button.disabled = false;
        if (!chunks.length || current.failed) {
          status.textContent = 'No se pudo terminar esta grabación. Puedes volver a intentarlo.';
          return;
        }
        const type = recorder.mimeType || chunks[0].type;
        const blob = new Blob(chunks,{type});
        const previousUrl = savedUrl;
        savedUrl = URL.createObjectURL(blob);
        preview.src = savedUrl;
        download.href = savedUrl;
        const stamp = new Date().toISOString().replace(/[:.]/g,'-');
        download.download = 'Espejo-'+(portrait?'vertical':'horizontal')+'-'+stamp+(type.includes('mp4')?'.mp4':'.webm');
        preview.hidden = download.hidden = false;
        if(previousUrl) URL.revokeObjectURL(previousUrl);
        status.textContent = 'Video listo para reproducir o guardar.';
      };
      recorder.start(1000);
      session = current;
      button.textContent = 'Detener';
      button.classList.add('active');
      format.disabled = true;
      status.textContent = 'Grabando · 0:00';
    } catch (error) {
      stream?.getTracks().forEach(track=>track.stop());
      status.textContent = 'No se pudo iniciar la grabación en este navegador.';
    }
  }
  button.addEventListener('click',()=>{if(session)stop();else start();});
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  window.addEventListener('pagehide',stop);
  return {
    orientation,stop,
    enable() { if (!session) button.disabled = !supported; },
    frame(now) {
      if (!session || session.recorder.state!=='recording' || now-session.last < 1000/30) return;
      const elapsed=Math.floor((now-session.started)/1000);
      if(elapsed!==session.seconds) {
        status.textContent='Grabando · '+Math.floor(elapsed/60)+':'+String(elapsed%60).padStart(2,'0');
        session.seconds=elapsed;
      }
      try { draw(session.ctx, session.portrait);session.last=now; }
      catch(e) {session.failed=true;stop();}
    }
  };
}

// Return every line, including wrapped names, so the recording can reserve exactly
// the space it needs for the legend before compositing the camera above it.
export function wrapLegend(ctx, text, width) {
  const lines=[];
  let line='';
  for (const word of text.split(/\s+/)) {
    const next = line ? line+' '+word : word;
    if (line && ctx.measureText(next).width>width) {lines.push(line);line=word;}
    else line=next;
  }
  if(line) lines.push(line);
  return lines;
}
