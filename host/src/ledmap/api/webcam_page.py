"""Standalone zero-install Mobile Safari / Browser Web Camera page (GET /cam).

Works on any iPhone (including iOS 15.8.x and MDM-locked phones), iPad, or
Android phone over HTTPS without installing an app or pairing via USB.
Uses same-origin HTTPS long-polling (not wss://) so self-signed LAN certs work
reliably on iOS 15 Safari right after tapping 'visit this website'.
"""
from __future__ import annotations


def render_webcam_html() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"/>
  <meta name="theme-color" content="#100f0f"/>
  <meta name="apple-mobile-web-app-capable" content="yes"/>
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent"/>
  <title>dotfun — LEDMap Web Cam</title>
  <style>
    @font-face{font-family:"Plus Jakarta Sans";src:url("/fonts/plus-jakarta-sans-latin.woff2") format("woff2");font-weight:200 800;font-display:swap}
    *{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
    html,body{height:100%;margin:0;background:#110f0d;color:#fffbed;font-family:"Plus Jakarta Sans",system-ui,sans-serif}
    body{display:flex;flex-direction:column;gap:12px;margin:auto;max-width:820px;padding:env(safe-area-inset-top,0) max(14px,env(safe-area-inset-right,0)) max(12px,env(safe-area-inset-bottom,0)) max(14px,env(safe-area-inset-left,0))}
    .row,.bar{display:flex;align-items:center;gap:8px}
    .bar{justify-content:space-between}
    header{min-height:50px;border-bottom:1px solid #3d322b}
    #brand{font-size:20px;letter-spacing:-1px;font-weight:800}
    #brand span{color:#ff3c00}
    #scene,#txtEndpoint{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    #scene{color:#e9cf77;font-weight:700;font-size:14px}
    #txtEndpoint{font-size:11px;color:#c9bfb2;max-width:42%}
    h1{font-size:clamp(18px,6vw,25px);letter-spacing:-.8px;margin:0}
    #stage{position:relative;flex:1;min-height:162px;border-radius:12px;background:#080706;border:1px solid #453931;overflow:hidden}
    video{width:100%;height:100%;object-fit:contain;position:absolute}
    #stage:before,#stage:after{content:"";position:absolute;inset:24% 0;border-block:1px solid #ffffff20;pointer-events:none;z-index:1}
    #stage:after{inset:0 33%;border-block:none;border-inline:1px solid #ffffff20}
    .crosshair{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);width:44px;height:44px;background:linear-gradient(#ffdf92,#ffdf92) center/1px 13px no-repeat,linear-gradient(#ffdf92,#ffdf92) center/13px 1px no-repeat;pointer-events:none}
    .crosshair:before,.crosshair:after{content:"";position:absolute;inset:0;border:1px solid #ffdf92;clip-path:polygon(0 0,22% 0,22% 100%,0 100%)}
    .crosshair:after{transform:rotate(180deg)}
    #txtStatus,#busyBar,#paintKey{position:absolute;z-index:2;left:10px;right:10px;color:#e9cf77;background:#100f0fea;border-radius:8px;padding:7px 10px;font-size:11px;font-weight:650}
    #txtStatus{top:10px;width:fit-content;max-width:calc(100% - 20px)}
    #busyBar,#paintKey{bottom:10px;text-align:center}
    #busyBar{z-index:4;font-size:13px}
    #paintKey{color:#fffbed;z-index:3}
    #paintKey b{color:#ff725a}
    #paintKey strong{color:#84aaff}
    #startOverlay{position:absolute;inset:0;z-index:3;display:flex;flex-direction:column;justify-content:center;align-items:center;background:radial-gradient(circle at 50% 38%,#321f17,transparent 62%),#14110f;padding:12px;text-align:center;font-size:13px;color:#cac0b8}
    #startOverlay p{margin:0 0 16px;max-width:275px;line-height:1.5}
    #startOverlay b{color:#fffbed;font-size:17px;display:block;margin-bottom:5px;letter-spacing:-.45px}
    #startOverlay svg{margin-bottom:14px;flex-shrink:0}
    @media(max-height:650px){#startOverlay svg,#startOverlay b{display:none}#startOverlay p{margin-bottom:8px}}
    #httpsWarn{color:#e9cf77;font-size:12px;max-height:60px;overflow:auto}
    #hudBottom{display:grid;gap:9px}
    #txtRemote,#coverage{font-size:12px;color:#dfd6cc;line-height:1.4;overflow-wrap:anywhere}
    #txtRemote:empty{display:none}
    button{border:1px solid #43372e;border-radius:10px;font:inherit;font-size:13px;font-weight:700;cursor:pointer;padding:0 12px;min-height:44px;color:#fffbed;background:#201b18;touch-action:manipulation}
    button:disabled{opacity:.42;cursor:not-allowed}
    button:focus-visible{outline:2px solid #e9cf77;outline-offset:2px}
    @media(prefers-reduced-motion:no-preference){button{transition:transform .12s,background .18s}button:enabled:active{transform:scale(.97)}}
    .row button{flex:1}
    #btnTouch,#btnFx{color:#e9cf77}
    #btnUndo{min-height:40px;font-size:12px;white-space:nowrap}
    #btnScan,#btnMap{min-height:56px;font-size:15px}
    #btnScan,#btnStartCam{background:#ff3c00;color:#110f0d;font-weight:800;border-color:transparent}
    #btnMap.on{border-color:#e9cf77;background:#362b1d;color:#e9cf77}
    .tools button{font-size:12px;padding:0 5px}
    #dimShield{position:fixed;inset:0;z-index:40;background:#000000f3;border:none;display:none;align-items:center;justify-content:center;color:#84786e;font-size:13px}
    @media(max-height:670px),(max-width:360px){body{gap:7px}header{min-height:42px}button{padding:0 8px;font-size:12px}#btnScan,#btnMap{min-height:48px}#hudBottom{gap:6px}}
    @media(orientation:landscape) and (max-height:520px){body{display:grid;grid-template-columns:minmax(0,1fr) minmax(295px,41%);grid-template-rows:auto 1fr auto;max-width:none;padding-top:8px}#stage{grid-row:1/4}header,.title,#hudBottom{grid-column:2}header{grid-row:1}.title{grid-row:2}#hudBottom{align-self:end}h1{font-size:18px}}
  </style>
</head>
<body>
  <header class="bar"><div id="brand">dot<span>fun</span></div><span id="scene">Web Cam</span><span id="txtEndpoint"></span></header>
  <div class="bar title">
    <h1>Field controls</h1>
    <button id="btnTouch">Touch workspace ↗</button>
  </div>
  <div id="stage">
    <video id="video" playsinline autoplay muted></video>
    <div class="crosshair"></div>
    <div id="txtStatus"></div>
    <div id="startOverlay">
      <svg aria-hidden="true" width="68" height="68" viewBox="0 0 68 68" fill="none" stroke-width="2" stroke-linejoin="round">
        <path stroke="#e9cf77" d="M3 18V4h14m34 0h14v14m0 32v14H51M17 64H3V50"/>
        <path stroke="#fffbed" d="M13 24h11l4-6h12l4 6h11v25H13z"/>
        <circle cx="34" cy="36" r="8" stroke="#ff6235"/>
      </svg>
      <p><b>Camera off</b>Start the back camera to include this phone in the next scan. You can control Studio without video.</p>
      <button id="btnStartCam">Start camera</button>
      <div id="httpsWarn" role="alert"></div>
    </div>
    <div id="paintKey" hidden>Measured off · <strong>Blue interpolated</strong> · <b>Red unmapped</b></div>
    <div id="busyBar" role="status" hidden></div>
  </div>
  <div id="hudBottom">
    <div class="bar">
      <div>
        <div id="coverage">Connecting to Studio…</div>
        <div id="txtRemote" role="status"></div>
      </div>
      <button id="btnUndo">Undo round</button>
    </div>
    <div class="row">
      <button id="btnScan">Scan round</button>
      <button id="btnMap" aria-pressed="false">Paint</button>
    </div>
    <div class="row tools">
      <button id="btnFx" aria-label="Play or stop effects">Toggle FX</button>
      <button id="btnFlip">Flip cam</button>
      <button id="btnReconnect">Reconnect</button>
      <button id="btnDim">Dim</button>
    </div>
  </div>
  <button id="dimShield">Screen dimmed · Tap to wake</button>

<script>
(function() {
  const video = document.getElementById('video');
  const txtEndpoint = document.getElementById('txtEndpoint');
  const txtStatus = document.getElementById('txtStatus');
  const txtRemote = document.getElementById('txtRemote');
  const busyBar = document.getElementById('busyBar');
  const hudBottom = document.getElementById('hudBottom');
  const startOverlay = document.getElementById('startOverlay');
  const btnStartCam = document.getElementById('btnStartCam');
  const httpsWarn = document.getElementById('httpsWarn');
  const dimShield = document.getElementById('dimShield');
  const btnTouch = document.getElementById('btnTouch');
  const paintKey = document.getElementById('paintKey');
  const btnScan = document.getElementById('btnScan');
  const btnMap = document.getElementById('btnMap');
  const btnUndo = document.getElementById('btnUndo');
  const btnFx = document.getElementById('btnFx');
  const btnDim = document.getElementById('btnDim');
  const btnFlip = document.getElementById('btnFlip');
  const btnReconnect = document.getElementById('btnReconnect');

  const isIOS = /iPhone|iPad|iPod/i.test(navigator.userAgent) ||
    (/Macintosh/i.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
  const platformName = isIOS ? 'ios' : 'web';

  let camId = localStorage.getItem('ledmap_webcam_id');
  if (!camId) {
    const rnd = Math.random().toString(16).slice(2, 8);
    camId = (isIOS ? 'ios-web:' : 'web:') + rnd;
    localStorage.setItem('ledmap_webcam_id', camId);
  }
  const deviceLabel = isIOS ? ('iPhone Web (' + camId.slice(-6) + ')') : ('Browser Cam (' + camId.slice(-6) + ')');

  let stream = null;
  let facingMode = 'environment';
  let running = false;
  let session = null;
  let resuming = false;
  let pausing = false;
  let previewTimer = null;
  let wakeLock = null;
  let jpegQuality = 0.88;
  let lastGravity = null;
  let frameCount = 0;
  let studioBusy = false;
  let studioScanning = false;
  let localBusy = false;
  let paintHolding = false;
  let lastWorkSeq = null;
  let lastCompletionSeq = null;
  let audioCtx = null;
  const audioBuffers = {};
  let audioPreloading = false;

  const lockableButtons = [btnScan, btnMap, btnUndo, btnFx, btnFlip, btnReconnect, btnTouch, btnStartCam];
  const cameraBase = '/api/webcam/' + encodeURIComponent(camId);
  txtEndpoint.textContent = location.host;

  async function updateScene() {
    try {
      const r = await fetch('/api/projects', { cache: 'no-store' });
      if (!r.ok) return;
      const data = await r.json();
      const project = data.projects.find(function(p) { return p.name === data.active; });
      document.getElementById('scene').textContent = data.active + (project && project.locked ? ' · locked' : '');
      document.getElementById('coverage').textContent = project
        ? project.measured_count + ' / ' + project.total_leds + ' measured · ' + project.rounds + ' rounds'
        : 'No scan rounds yet';
    } catch (_) {}
  }

  function preloadVoiceClips() {
    if (audioPreloading || !audioCtx) return;
    audioPreloading = true;
    ['scan_started', 'scan_complete'].forEach(function(name) {
      fetch('/api/audio/' + name + '.mp3')
        .then(function(r) { return r.ok ? r.arrayBuffer() : null; })
        .then(function(ab) {
          if (!ab || !audioCtx) return;
          audioCtx.decodeAudioData(ab.slice(0), function(decoded) {
            audioBuffers[name] = decoded;
          }, function() {});
        })
        .catch(function() {});
    });
  }

  function unlockAudio() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!audioCtx) audioCtx = new AC();
      if (audioCtx.state === 'suspended') {
        audioCtx.resume().catch(function() {});
      }
      const buf = audioCtx.createBuffer(1, 1, 22050);
      const src = audioCtx.createBufferSource();
      src.buffer = buf;
      src.connect(audioCtx.destination);
      src.start(0);
      preloadVoiceClips();
    } catch (_) {}
  }

  function playVoiceClip(name) {
    try {
      if (audioCtx && audioBuffers[name]) {
        if (audioCtx.state === 'suspended') {
          audioCtx.resume().catch(function() {});
        }
        const src = audioCtx.createBufferSource();
        src.buffer = audioBuffers[name];
        src.connect(audioCtx.destination);
        src.start(0);
        return true;
      }
      const el = new Audio('/api/audio/' + name + '.mp3');
      el.play().catch(function() {});
      return true;
    } catch (_) {
      return false;
    }
  }

  function playSynthTone(isError) {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) {
        if (!audioCtx) audioCtx = new AC();
        if (audioCtx.state === 'suspended') {
          audioCtx.resume().catch(function() {});
        }
        const now = audioCtx.currentTime + 0.02;
        const notes = isError
          ? [[330.0, 0.0, 0.14], [246.94, 0.17, 0.22]]
          : [[523.25, 0.0, 0.13], [659.25, 0.12, 0.13], [1046.5, 0.24, 0.28]];
        notes.forEach(function(item) {
          const osc = audioCtx.createOscillator();
          const gain = audioCtx.createGain();
          osc.type = isError ? 'sawtooth' : 'triangle';
          osc.frequency.setValueAtTime(item[0], now + item[1]);
          gain.gain.setValueAtTime(0.0001, now + item[1]);
          gain.gain.exponentialRampToValueAtTime(isError ? 0.22 : 0.35, now + item[1] + 0.015);
          gain.gain.exponentialRampToValueAtTime(0.0001, now + item[1] + item[2]);
          osc.connect(gain);
          gain.connect(audioCtx.destination);
          osc.start(now + item[1]);
          osc.stop(now + item[1] + item[2] + 0.02);
        });
      }
    } catch (_) {}
  }

  function playScanStartedSound() {
    if (!playVoiceClip('scan_started')) playSynthTone(false);
    try { if (navigator.vibrate) navigator.vibrate([70]); } catch (_) {}
  }

  function playDoneSound(isError) {
    if (isError) {
      playSynthTone(true);
    } else if (!playVoiceClip('scan_complete')) {
      playSynthTone(false);
    }
    try {
      if (navigator.vibrate) {
        navigator.vibrate(isError ? [180, 80, 180] : [90, 50, 140]);
      }
    } catch (_) {}
  }

  function updateUiBusyState() {
    const locked = studioBusy || localBusy || pausing || (!!session && !running);
    lockableButtons.forEach(function(b) { b.disabled = locked; });
    // While a scan runs, the scan button stays live and cancels it.
    btnScan.disabled = locked && !studioScanning;
    btnScan.textContent = studioScanning ? 'Cancel scan' : 'Scan round';
    btnFlip.disabled = btnReconnect.disabled = locked || !running;
    btnDim.disabled = !running;
    hudBottom.classList.toggle('is-busy', locked);
  }

  function setPaintHolding(on) {
    paintHolding = on;
    btnMap.classList.toggle('on', on);
    btnMap.setAttribute('aria-pressed', String(on));
    btnMap.textContent = on ? 'Stop Paint' : 'Paint';
    paintKey.hidden = !on;
  }

  function applyStudioStatus(st) {
    if (!st || typeof st !== 'object') return;
    studioBusy = !!st.busy;
    studioScanning = !!st.scanning;
    updateUiBusyState();
    setPaintHolding(!!st.paint_holding);
    if (typeof st.work_seq === 'number') {
      if (lastWorkSeq === null) {
        lastWorkSeq = st.work_seq;
      } else if (st.work_seq > lastWorkSeq) {
        lastWorkSeq = st.work_seq;
        if (studioBusy && (st.task === 'scan' || st.scanning)) {
          playScanStartedSound();
        }
      }
    }
    if (studioBusy) {
      const pct = typeof st.pct === 'number' && st.pct > 0 ? (' (' + st.pct + '%)') : '';
      busyBar.hidden = false;
      if (st.task === 'scan' || st.scanning) {
        busyBar.textContent = '⚠ Scanning in progress — do not move cameras' + pct + (st.message ? (' · ' + st.message) : '');
      } else {
        busyBar.textContent = '⏳ Working' + pct + ': ' + (st.message || st.task || 'Studio busy...');
      }
    } else {
      busyBar.hidden = true;
    }
    if (typeof st.completion_seq === 'number') {
      if (lastCompletionSeq === null) {
        lastCompletionSeq = st.completion_seq;
      } else if (st.completion_seq > lastCompletionSeq && !studioBusy) {
        lastCompletionSeq = st.completion_seq;
        const isErr = st.last_completion_status === 'error';
        if (st.last_completion_message) {
          txtRemote.textContent = (isErr ? '⚠ ' : '✓ ') + st.last_completion_message;
        }
        playDoneSound(isErr);
        updateScene();
      }
    }
  }

  document.addEventListener('pointerdown', unlockAudio, { passive: true });

  const fullCanvas = document.createElement('canvas');
  const fullCtx = fullCanvas.getContext('2d');
  const prevCanvas = document.createElement('canvas');
  const prevCtx = prevCanvas.getContext('2d');

  if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    const httpsTarget = 'https://' + location.hostname + ':8443/cam';
    httpsWarn.style.display = 'block';
    httpsWarn.innerHTML = 'iPhone Safari requires HTTPS for camera access.<br/><a href="' + httpsTarget +
      '" style="color:#ff3c00;font-weight:700">Open ' + httpsTarget + '</a> (tap Show Details → visit this website once).';
  }

  function estimateIntrinsics(w, h) {
    const maxDim = Math.max(w, h, 1);
    const f = maxDim / (2.0 * Math.tan((65.0 * Math.PI) / 360.0));
    return { fx: f, fy: f, cx: w / 2.0, cy: h / 2.0, dist: [0, 0, 0, 0, 0], source: 'estimated_fov' };
  }

  function updateGravity(ev) {
    const a = ev.accelerationIncludingGravity;
    if (!a || a.x == null || a.y == null || a.z == null) return;
    const n = Math.hypot(a.x, a.y, a.z);
    if (n < 1.0) return;
    // On iOS Safari, accelerationIncludingGravity points downward (~ -9.8 on Y when upright portrait).
    // On Android Chrome, it points upward (~ +9.8 on Y). Normalize to downward in portrait frame.
    const sign = isIOS ? 1.0 : -1.0;
    const dx = (sign * a.x) / n;
    const dy = (sign * a.y) / n;
    const dz = (sign * a.z) / n;
    // Portrait upright OpenCV camera coords: x=right (+dx), y=down (-dy), z=into scene (-dz)
    const g = [dx, -dy, -dz];
    if (!lastGravity) {
      lastGravity = g;
    } else {
      lastGravity = [
        0.85 * lastGravity[0] + 0.15 * g[0],
        0.85 * lastGravity[1] + 0.15 * g[1],
        0.85 * lastGravity[2] + 0.15 * g[2]
      ];
    }
  }

  async function requestWakeLock() {
    try {
      if ('wakeLock' in navigator && navigator.wakeLock) {
        const lock = await navigator.wakeLock.request('screen');
        if (running && !document.hidden && (!wakeLock || wakeLock.released)) wakeLock = lock;
        else await lock.release();
      }
    } catch (_) {}
  }

  function stopCamera() {
    running = false;
    clearInterval(previewTimer);
    if (session) session.abort();
    session = null;
    window.removeEventListener('devicemotion', updateGravity);
    if (wakeLock) wakeLock.release().catch(function() {});
    wakeLock = null;
    if (stream) stream.getTracks().forEach(function(t) { t.stop(); });
    stream = null;
    video.srcObject = null;
    startOverlay.style.display = 'flex';
    btnStartCam.textContent = 'Start camera';
    updateUiBusyState();
  }

  async function pauseCamera(action) {
    if (pausing || localBusy || studioBusy || (session && !running)) return;
    pausing = true;
    updateUiBusyState();
    try {
      if (running) {
        // Host refuses the transition if another client started a scan.
        const r = await fetch(cameraBase + '/pause', { method: 'POST' });
        if (r.status === 409) {
          txtRemote.textContent = 'Wait for Studio to finish and try again.';
          return;
        }
        if (!r.ok && r.status !== 404) throw new Error('Studio did not respond.');
        stopCamera();
        resuming = true;
      }
      if (action === 'touch') {
        if (resuming) sessionStorage.setItem('ledmap_resume_cam', '1');
        location.assign('/?touch=1');
      } else if (!document.hidden) {
        if (action === 'flip') facingMode = facingMode === 'environment' ? 'user' : 'environment';
        startCamera();
      }
    } catch (e) {
      if (document.hidden && running && !studioBusy) {
        stopCamera();
        resuming = true;
      }
      txtRemote.textContent = 'Could not switch views. ' + e.message;
    } finally {
      pausing = false;
      updateUiBusyState();
    }
  }

  async function startCamera() {
    resuming = false;
    unlockAudio();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      txtRemote.textContent = 'Camera unavailable. Open Web Cam over HTTPS.';
      return;
    }
    stopCamera();
    session = new AbortController();
    const signal = session.signal;
    updateUiBusyState();
    btnStartCam.textContent = 'Starting camera...';

    // Request iOS motion permission inside the user tap gesture if available
    try {
      if (typeof DeviceMotionEvent !== 'undefined' && typeof DeviceMotionEvent.requestPermission === 'function') {
        await DeviceMotionEvent.requestPermission();
      }
    } catch (_) {}
    if (signal.aborted) return;
    window.addEventListener('devicemotion', updateGravity);

    try {
      const constraints = {
        audio: false,
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1920 },
          height: { ideal: 1080 }
        }
      };
      const acquired = await navigator.mediaDevices.getUserMedia(constraints);
      if (signal.aborted) {
        acquired.getTracks().forEach(function(track) { track.stop(); });
        return;
      }
      stream = acquired;
      video.srcObject = stream;
      await video.play();
      await waitForVideoDims();
      if (signal.aborted) return;
      await registerWithStudio(signal);
      if (signal.aborted) return;
      startOverlay.style.display = 'none';
      running = true;
      updateUiBusyState();
      if (!document.hidden) requestWakeLock();
      startLoops(signal);
      if (document.hidden) pauseCamera('hidden');
    } catch (err) {
      if (signal.aborted) return;
      stopCamera();
      btnStartCam.textContent = 'Retry camera';
      httpsWarn.style.display = 'block';
      httpsWarn.textContent = 'Camera error: ' + (err && err.message ? err.message : String(err));
    }
  }

  function waitForVideoDims() {
    return new Promise(function(resolve) {
      if (video.videoWidth > 0 && video.videoHeight > 0) return resolve();
      const t = setInterval(function() {
        if (video.videoWidth > 0 && video.videoHeight > 0) {
          clearInterval(t);
          resolve();
        }
      }, 60);
      setTimeout(function() { clearInterval(t); resolve(); }, 3000);
    });
  }

  async function registerWithStudio(signal) {
    const w = video.videoWidth || 1280;
    const h = video.videoHeight || 720;
    const payload = {
      id: camId,
      name: deviceLabel,
      model: isIOS ? 'iPhone Safari' : 'Browser Camera',
      platform: platformName,
      width: w,
      height: h,
      intrinsics: estimateIntrinsics(w, h),
      gravity_cam: lastGravity
    };
    txtEndpoint.textContent = location.host + ' · ' + camId;
    const r = await fetch('/api/webcam/register', {
      signal,
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!r.ok) throw new Error('Register HTTP ' + r.status);
    try {
      const regData = await r.json();
      if (regData && regData.status) applyStudioStatus(regData.status);
    } catch (_) {}
    txtStatus.textContent = 'LIVE · ' + w + ' × ' + h + ' · Auto exposure · Brightness 80–120';
    updateScene();
  }

  function captureCanvasBlob(canvas, ctx, maxSide, quality) {
    return new Promise(function(resolve) {
      const vw = video.videoWidth || 1280;
      const vh = video.videoHeight || 720;
      let tw = vw, th = vh;
      if (maxSide && Math.max(vw, vh) > maxSide) {
        const s = maxSide / Math.max(vw, vh);
        tw = Math.max(64, Math.round(vw * s));
        th = Math.max(64, Math.round(vh * s));
      }
      if (canvas.width !== tw || canvas.height !== th) {
        canvas.width = tw;
        canvas.height = th;
      }
      ctx.drawImage(video, 0, 0, tw, th);
      canvas.toBlob(function(blob) {
        resolve({ blob: blob, width: tw, height: th });
      }, 'image/jpeg', quality);
    });
  }

  async function handleCaptureCmd(reqId, signal) {
    const tsNs = Math.round(performance.now() * 1e6);
    const res = await captureCanvasBlob(fullCanvas, fullCtx, 0, jpegQuality);
    if (!res.blob || signal.aborted) return;
    frameCount += 1;
    const url = cameraBase + '/frame?req_id=' +
      encodeURIComponent(reqId || '') + '&ts_ns=' + tsNs + '&w=' + res.width + '&h=' + res.height;
    await fetch(url, {
      signal,
      method: 'POST',
      headers: { 'Content-Type': 'image/jpeg' },
      body: res.blob
    });
    txtStatus.textContent = 'LIVE | ' + res.width + 'x' + res.height + ' | Captured #' + frameCount;
  }

  async function handleConfigCmd(cfg) {
    if (!stream || !cfg) return;
    if (typeof cfg.jpeg_quality === 'number') {
      jpegQuality = cfg.jpeg_quality > 1 ? Math.min(0.98, Math.max(0.3, cfg.jpeg_quality / 100)) : Math.min(0.98, Math.max(0.3, cfg.jpeg_quality));
    }
    const track = stream.getVideoTracks()[0];
    if (!track || !track.getCapabilities || !track.applyConstraints) return;
    try {
      const caps = track.getCapabilities();
      const adv = {};
      if (cfg.led_preset || cfg.ae_lock) {
        if (caps.exposureMode && caps.exposureMode.indexOf('manual') >= 0) adv.exposureMode = 'manual';
        if (caps.exposureCompensation && typeof caps.exposureCompensation.min === 'number') {
          adv.exposureCompensation = caps.exposureCompensation.min;
        }
        if (caps.whiteBalanceMode && caps.whiteBalanceMode.indexOf('manual') >= 0) adv.whiteBalanceMode = 'manual';
        if (caps.focusMode && caps.focusMode.indexOf('manual') >= 0) adv.focusMode = 'manual';
      } else if (cfg.auto_preset) {
        if (caps.exposureMode && caps.exposureMode.indexOf('continuous') >= 0) adv.exposureMode = 'continuous';
        if (caps.whiteBalanceMode && caps.whiteBalanceMode.indexOf('continuous') >= 0) adv.whiteBalanceMode = 'continuous';
        if (caps.focusMode && caps.focusMode.indexOf('continuous') >= 0) adv.focusMode = 'continuous';
      }
      if (Object.keys(adv).length > 0) {
        await track.applyConstraints({ advanced: [adv] });
      }
    } catch (_) {}
  }

  async function pollLoop(signal) {
    while (!signal.aborted) {
      try {
        const r = await fetch(cameraBase + '/poll', { signal, cache: 'no-store' });
        if (r.status === 404) {
          if (pausing) await new Promise(function(resolve) { setTimeout(resolve, 250); });
          else await registerWithStudio(signal);
          continue;
        }
        if (!r.ok) {
          await new Promise(function(res) { setTimeout(res, 1000); });
          continue;
        }
        const msg = await r.json();
        if (msg && msg.status) applyStudioStatus(msg.status);
        if (msg.cmd === 'capture') {
          await handleCaptureCmd(msg.req_id, signal);
        } else if (msg.cmd === 'config') {
          await handleConfigCmd(msg.config);
        } else if (msg.cmd === 'noop' && !document.hidden) {
          updateScene();
        }
      } catch (e) {
        if (signal.aborted) return;
        txtRemote.textContent = 'Reconnecting to Studio...';
        await new Promise(function(res) { setTimeout(res, 1200); });
        if (!pausing && !signal.aborted) {
          try { await registerWithStudio(signal); } catch (_) {}
        }
      }
    }
  }

  function startLoops(signal) {
    pollLoop(signal);
    if (previewTimer) clearInterval(previewTimer);
    let busy = false;
    previewTimer = setInterval(async function() {
      if (signal.aborted || busy || document.hidden || pausing || video.readyState < 2) return;
      busy = true;
      try {
        const res = await captureCanvasBlob(prevCanvas, prevCtx, 480, 0.65);
        if (res.blob && !signal.aborted && !document.hidden && !pausing) {
          const vw = video.videoWidth || res.width;
          const vh = video.videoHeight || res.height;
          let url = cameraBase + '/preview-frame?w=' + vw + '&h=' + vh;
          if (lastGravity) {
            url += '&gx=' + lastGravity[0].toFixed(4) + '&gy=' + lastGravity[1].toFixed(4) + '&gz=' + lastGravity[2].toFixed(4);
          }
          const pr = await fetch(url, {
            signal,
            method: 'POST',
            headers: { 'Content-Type': 'image/jpeg' },
            body: res.blob
          });
          if (pr.ok) {
            try {
              const pd = await pr.json();
              if (pd && pd.status) applyStudioStatus(pd.status);
            } catch (_) {}
          }
        }
      } catch (_) {
      } finally {
        busy = false;
      }
    }, 350);
  }

  async function postJson(path, body) {
    const r = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {})
    });
    const text = await r.text();
    let obj = {};
    try { obj = JSON.parse(text); } catch (_) {}
    if (!r.ok) throw new Error(obj.detail || ('HTTP ' + r.status));
    return obj;
  }

  btnStartCam.addEventListener('click', startCamera);
  btnTouch.addEventListener('click', function() { pauseCamera('touch'); });

  btnScan.addEventListener('click', async function() {
    if (studioScanning) {
      try { await postJson('/api/scan/cancel', {}); }
      catch (e) { txtRemote.textContent = 'Cannot cancel scan. ' + e.message; }
      return;
    }
    if (studioBusy || localBusy) return;
    unlockAudio();
    localBusy = true;
    updateUiBusyState();
    txtRemote.textContent = '⚡ Locking AE & scanning all cameras...';
    try {
      await postJson('/api/cameras/lock-all', {});
      const resp = await postJson('/api/scan/start', { mode: 'ternary_ecc', brightness: 115, settle_ms: 150, paint_after_scan: true });
      setPaintHolding(!!resp.paint_holding);
      txtRemote.textContent = '✓ ' + (resp.summary_text || 'Scan complete!');
    } catch (e) {
      txtRemote.textContent = 'Scan error: ' + e.message;
    } finally {
      localBusy = false;
      updateUiBusyState();
    }
  });

  btnMap.addEventListener('click', async function() {
    if (studioBusy || localBusy) return;
    unlockAudio();
    localBusy = true;
    updateUiBusyState();
    txtRemote.textContent = paintHolding ? 'Turning Paint Unmapped off...' : 'Painting unmapped LEDs red...';
    try {
      const r = await postJson(paintHolding ? '/api/map/paint-coverage/stop' : '/api/map/paint-coverage', {});
      setPaintHolding(!!r.holding);
      txtRemote.textContent = r.summary_text || (r.holding ? 'Paint on' : 'Paint off');
    } catch (e) { txtRemote.textContent = 'Error: ' + e.message; }
    finally {
      localBusy = false;
      updateUiBusyState();
    }
  });

  btnUndo.addEventListener('click', async function() {
    if (studioBusy || localBusy) return;
    unlockAudio();
    localBusy = true;
    updateUiBusyState();
    txtRemote.textContent = 'Undoing last round...';
    try {
      const r = await postJson('/api/rounds/undo-last', {});
      txtRemote.textContent = '✓ ' + (r.summary_text || 'Undid last round');
    } catch (e) { txtRemote.textContent = 'Error: ' + e.message; }
    finally {
      localBusy = false;
      updateUiBusyState();
    }
  });

  btnFx.addEventListener('click', async function() {
    if (studioBusy || localBusy) return;
    unlockAudio();
    localBusy = true;
    updateUiBusyState();
    txtRemote.textContent = 'Toggling 3D FX...';
    try {
      const r = await postJson('/api/effects/toggle', {});
      txtRemote.textContent = '✓ ' + (r.summary_text || 'Toggled 3D FX');
    } catch (e) { txtRemote.textContent = 'Error: ' + e.message; }
    finally {
      localBusy = false;
      updateUiBusyState();
    }
  });

  btnDim.addEventListener('click', function() { dimShield.style.display = 'flex'; });
  dimShield.addEventListener('click', function() { dimShield.style.display = 'none'; });

  btnFlip.addEventListener('click', function() { pauseCamera('flip'); });

  btnReconnect.addEventListener('click', async function() {
    txtRemote.textContent = 'Re-registering with Studio...';
    try { await registerWithStudio(session.signal); } catch (e) { txtRemote.textContent = 'Error: ' + e.message; }
  });

  async function refreshStatus() {
    if (document.hidden && !running) return;
    try {
      const r = await fetch('/api/status', { cache: 'no-store' });
      if (!r.ok) throw new Error();
      applyStudioStatus(await r.json());
      if (document.hidden && running && !studioBusy) pauseCamera('hidden');
    } catch (_) {
      txtRemote.textContent = 'Waiting for Studio…';
    }
  }

  function resumeCamera() {
    if (document.hidden) return;
    if (resuming || sessionStorage.getItem('ledmap_resume_cam')) {
      sessionStorage.removeItem('ledmap_resume_cam');
      startCamera();
    } else if (running) {
      requestWakeLock();
    }
  }

  window.addEventListener('pagehide', stopCamera);
  window.addEventListener('pageshow', resumeCamera);
  document.addEventListener('visibilitychange', function() {
    if (document.hidden) {
      if (running) pauseCamera('hidden');
    } else {
      resumeCamera();
      refreshStatus();
    }
  });
  setInterval(function() {
    if (!running || document.hidden || video.readyState < 2) refreshStatus();
  }, 1200);
  updateUiBusyState();
  updateScene();
  refreshStatus();
})();
</script>
</body>
</html>"""
