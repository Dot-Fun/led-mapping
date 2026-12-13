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
  <meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover"/>
  <meta name="theme-color" content="#100f0f"/>
  <meta name="apple-mobile-web-app-capable" content="yes"/>
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent"/>
  <title>dotfun — LEDMap Web Cam</title>
  <style>
    *{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
    html,body{margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:#100f0f;color:#fffbed;font-family:-apple-system,BlinkMacSystemFont,'Plus Jakarta Sans',system-ui,sans-serif}
    #stage{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;background:#100f0f}
    video{width:100%;height:100%;object-fit:contain;background:#0a0909}
    .hud-top{position:fixed;top:0;left:0;right:0;padding:calc(env(safe-area-inset-top, 10px) + 10px) 14px 12px;background:rgba(16,15,15,0.82);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);z-index:10}
    .brand{display:flex;align-items:baseline;gap:0}
    .brand .dot{font-size:20px;font-weight:800;color:#fffbed}
    .brand .fun{font-size:20px;font-weight:800;color:#ff3c00}
    .brand .tag{margin-left:10px;font-size:11px;font-weight:700;letter-spacing:.12em;color:#e9cf77}
    .mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
    #txtEndpoint{margin-top:4px;font-size:12px;color:#e9cf77;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    #txtStatus{margin-top:3px;font-size:11px;color:#a69c95;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    #txtRemote{margin-top:4px;font-size:12px;color:#4ade80;line-height:1.35}
    #busyBar{display:none;margin-top:6px;padding:7px 10px;border-radius:8px;background:rgba(245,158,11,0.18);border:1px solid rgba(245,158,11,0.55);color:#fde68a;font-size:12px;font-weight:700;line-height:1.35}
    .hud-bottom{position:fixed;bottom:0;left:0;right:0;padding:10px 10px calc(env(safe-area-inset-bottom, 10px) + 10px);background:rgba(16,15,15,0.88);backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);z-index:10;display:flex;flex-direction:column;gap:6px}
    .hud-bottom.is-busy button:not(#btnDim):disabled{opacity:0.35;pointer-events:none}
    .row{display:flex;gap:6px}
    button{border:none;border-radius:10px;font-family:inherit;font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;padding:0 8px;transition:opacity 0.15s ease}
    button:active{transform:scale(0.97)}
    button:disabled{opacity:0.35;cursor:not-allowed}
    .row1 button{height:50px;font-size:13px}
    .row2 button{height:40px;font-size:12px;font-weight:600;background:#1e1a18;color:#dfd6cc;flex:1}
    #btnScan{flex:1.55;background:#ff3c00;color:#fffbed}
    #btnMap{flex:1;background:#26211e;color:#fffbed}
    #btnMap.on{background:#15803d}
    #btnUndo{flex:0.75;background:#26211e;color:#fffbed;font-size:16px}
    #btnFx{flex:0.9;background:#26211e;color:#e9cf77}
    #btnFlip{color:#e9cf77}
    #startOverlay{position:fixed;inset:0;z-index:30;background:rgba(16,15,15,0.94);display:flex;align-items:center;justify-content:center;padding:24px}
    .start-card{max-width:380px;width:100%;background:#181514;border:1px solid rgba(255,251,237,0.14);border-radius:18px;padding:24px;text-align:left;box-shadow:0 24px 60px rgba(0,0,0,0.65)}
    .start-card h1{margin:12px 0 8px;font-size:21px}
    .start-card p{margin:0 0 18px;font-size:14px;color:#a69c95;line-height:1.5}
    #btnStartCam{width:100%;height:52px;background:#ff3c00;color:#fffbed;font-size:16px;border-radius:12px;box-shadow:0 8px 24px rgba(255,60,0,0.35)}
    .warn{margin-top:12px;padding:11px 13px;border-radius:10px;background:rgba(233,207,119,0.1);border:1px solid rgba(233,207,119,0.3);color:#e9cf77;font-size:12px;line-height:1.5;display:none}
    #dimShield{position:fixed;inset:0;z-index:40;background:rgba(0,0,0,0.94);display:none;align-items:center;justify-content:center;color:#555;font-size:13px;letter-spacing:.06em;text-transform:uppercase}
  </style>
</head>
<body>
  <div id="stage">
    <video id="video" playsinline autoplay muted></video>
  </div>

  <div class="hud-top">
    <div class="brand">
      <span class="dot">dot</span><span class="fun">fun</span>
      <span class="tag">LEDMAP CAM · WEB</span>
    </div>
    <div id="txtEndpoint" class="mono">Initializing...</div>
    <div id="txtStatus" class="mono">Tap Start Camera to join Studio fleet</div>
    <div id="txtRemote" class="mono">Studio: ready</div>
    <div id="busyBar" class="mono">⏳ Studio working...</div>
  </div>

  <div class="hud-bottom" id="hudBottom">
    <div class="row row1">
      <button id="btnScan">⚡ SCAN ROUND</button>
      <button id="btnMap">🎯 PAINT</button>
      <button id="btnUndo">↩</button>
      <button id="btnFx">▶ FX</button>
    </div>
    <div class="row row2">
      <button id="btnDim">Dim</button>
      <button id="btnFlip">Flip Cam</button>
      <button id="btnReconnect">Reconnect</button>
    </div>
  </div>

  <div id="startOverlay">
    <div class="start-card">
      <div class="brand">
        <span class="dot">dot</span><span class="fun">fun</span>
        <span class="tag">INSTANT WEB CAM</span>
      </div>
      <h1>Join 3D LED Studio</h1>
      <p>No app install needed. Tap below to allow the back camera—this phone will join the Studio camera fleet automatically over Wi-Fi.</p>
      <button id="btnStartCam">📷 Start Back Camera</button>
      <div id="httpsWarn" class="warn"></div>
    </div>
  </div>

  <div id="dimShield">Screen dimmed — tap anywhere to wake</div>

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
  let polling = false;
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

  const lockableButtons = [btnScan, btnMap, btnUndo, btnFx, btnFlip, btnReconnect];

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
    const locked = studioBusy || localBusy;
    lockableButtons.forEach(function(b) { b.disabled = locked; });
    // While a scan runs, the scan button stays live and cancels it.
    btnScan.disabled = locked && !studioScanning;
    btnScan.textContent = studioScanning ? '✕ CANCEL SCAN' : '⚡ SCAN ROUND';
    if (hudBottom) hudBottom.classList.toggle('is-busy', locked);
  }

  function setPaintHolding(on) {
    paintHolding = on;
    btnMap.classList.toggle('on', on);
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
      busyBar.style.display = 'block';
      if (st.task === 'scan' || st.scanning) {
        busyBar.textContent = '⚠ Scanning in progress — do not move cameras' + pct + (st.message ? (' · ' + st.message) : '');
      } else {
        busyBar.textContent = '⏳ Working' + pct + ': ' + (st.message || st.task || 'Studio busy...');
      }
    } else {
      busyBar.style.display = 'none';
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

  function startMotionListener() {
    window.addEventListener('devicemotion', function(ev) {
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
    });
  }

  async function requestWakeLock() {
    try {
      if ('wakeLock' in navigator && navigator.wakeLock) {
        wakeLock = await navigator.wakeLock.request('screen');
      }
    } catch (_) {}
  }

  async function startCamera() {
    unlockAudio();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      txtStatus.textContent = 'Camera API unavailable — open over HTTPS (:8443/cam)';
      return;
    }
    btnStartCam.disabled = true;
    btnStartCam.textContent = 'Starting camera...';

    // Request iOS motion permission inside the user tap gesture if available
    try {
      if (typeof DeviceMotionEvent !== 'undefined' && typeof DeviceMotionEvent.requestPermission === 'function') {
        await DeviceMotionEvent.requestPermission();
      }
    } catch (_) {}
    startMotionListener();

    if (stream) {
      stream.getTracks().forEach(function(t) { t.stop(); });
      stream = null;
    }

    try {
      const constraints = {
        audio: false,
        video: {
          facingMode: { ideal: facingMode },
          width: { ideal: 1920 },
          height: { ideal: 1080 }
        }
      };
      stream = await navigator.mediaDevices.getUserMedia(constraints);
      video.srcObject = stream;
      await video.play();
      await waitForVideoDims();
      startOverlay.style.display = 'none';
      running = true;
      requestWakeLock();
      await registerWithStudio();
      startLoops();
    } catch (err) {
      btnStartCam.disabled = false;
      btnStartCam.textContent = '📷 Retry Back Camera';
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

  async function registerWithStudio() {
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
    txtEndpoint.textContent = location.origin + '  (' + camId + ')';
    const r = await fetch('/api/webcam/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!r.ok) throw new Error('Register HTTP ' + r.status);
    try {
      const regData = await r.json();
      if (regData && regData.status) applyStudioStatus(regData.status);
    } catch (_) {}
    txtStatus.textContent = 'LIVE | ' + w + 'x' + h + ' | Safari AE (use brightness 80-120)';
    txtRemote.textContent = '✓ Connected to Studio: ' + location.origin;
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

  async function handleCaptureCmd(reqId) {
    const tsNs = Math.round(performance.now() * 1e6);
    const res = await captureCanvasBlob(fullCanvas, fullCtx, 0, jpegQuality);
    if (!res.blob) return;
    frameCount += 1;
    const url = '/api/webcam/' + encodeURIComponent(camId) + '/frame?req_id=' +
      encodeURIComponent(reqId || '') + '&ts_ns=' + tsNs + '&w=' + res.width + '&h=' + res.height;
    await fetch(url, {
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

  async function pollLoop() {
    if (polling) return;
    polling = true;
    while (running) {
      try {
        const r = await fetch('/api/webcam/' + encodeURIComponent(camId) + '/poll', { cache: 'no-store' });
        if (r.status === 404) {
          await registerWithStudio();
          continue;
        }
        if (!r.ok) {
          await new Promise(function(res) { setTimeout(res, 1000); });
          continue;
        }
        const msg = await r.json();
        if (msg && msg.status) applyStudioStatus(msg.status);
        if (msg.cmd === 'capture') {
          await handleCaptureCmd(msg.req_id);
        } else if (msg.cmd === 'config') {
          await handleConfigCmd(msg.config);
        }
      } catch (e) {
        txtRemote.textContent = 'Reconnecting to Studio...';
        await new Promise(function(res) { setTimeout(res, 1200); });
        try { await registerWithStudio(); } catch (_) {}
      }
    }
    polling = false;
  }

  function startLoops() {
    pollLoop();
    if (previewTimer) clearInterval(previewTimer);
    let busy = false;
    previewTimer = setInterval(async function() {
      if (!running || busy || video.readyState < 2) return;
      busy = true;
      try {
        const res = await captureCanvasBlob(prevCanvas, prevCtx, 480, 0.65);
        if (res.blob) {
          const vw = video.videoWidth || res.width;
          const vh = video.videoHeight || res.height;
          let url = '/api/webcam/' + encodeURIComponent(camId) + '/preview-frame?w=' + vw + '&h=' + vh;
          if (lastGravity) {
            url += '&gx=' + lastGravity[0].toFixed(4) + '&gy=' + lastGravity[1].toFixed(4) + '&gz=' + lastGravity[2].toFixed(4);
          }
          const pr = await fetch(url, {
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

  btnScan.addEventListener('click', async function() {
    if (studioScanning) { postJson('/api/scan/cancel', {}).catch(function() {}); return; }
    if (studioBusy || localBusy) return;
    unlockAudio();
    localBusy = true;
    updateUiBusyState();
    txtRemote.textContent = '⚡ Locking AE & scanning all cameras...';
    try {
      await postJson('/api/cameras/lock-all', {});
      const resp = await postJson('/api/scan/start', { mode: 'ternary_ecc', brightness: 115, settle_ms: 150 });
      try { await postJson('/api/map/paint-coverage', {}); } catch (_) {}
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
      txtRemote.textContent = '✓ ' + (r.summary_text || 'Holding: RED unmapped · BLUE interpolated · measured OFF');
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

  btnFlip.addEventListener('click', function() {
    facingMode = (facingMode === 'environment') ? 'user' : 'environment';
    startCamera();
  });

  btnReconnect.addEventListener('click', async function() {
    txtRemote.textContent = 'Re-registering with Studio...';
    try { await registerWithStudio(); } catch (e) { txtRemote.textContent = 'Error: ' + e.message; }
  });

  document.addEventListener('visibilitychange', function() {
    if (document.visibilityState === 'visible' && running) {
      requestWakeLock();
      registerWithStudio().catch(function() {});
    }
  });
})();
</script>
</body>
</html>"""
