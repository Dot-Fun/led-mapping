import Foundation

enum WebViewHTML {
    static func pageHTML(port: UInt16, hostName: String) -> String {
        let safeHost = hostName
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;")
        return """
        <!doctype html>
        <html lang="en">
        <head>
          <meta charset="utf-8" />
          <meta name="viewport" content="width=device-width, initial-scale=1" />
          <title>LED Mapping Camera View — \(safeHost):\(port)</title>
          <style>
            :root {
              color-scheme: dark;
              --bg: #08080a;
              --bar: #131318;
              --border: rgba(255, 255, 255, 0.12);
              --text: #f3f3f5;
              --muted: #9a9aa6;
              --accent: #ff4f17;
              --ok: #30d158;
              --warn: #ff9f0a;
              --err: #ff453a;
            }
            * { box-sizing: border-box; }
            html, body {
              margin: 0;
              width: 100%;
              height: 100%;
              background: var(--bg);
              color: var(--text);
              font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif;
              overflow: hidden;
              display: flex;
              flex-direction: column;
            }
            header {
              height: 46px;
              flex: 0 0 46px;
              display: flex;
              align-items: center;
              justify-content: space-between;
              gap: 12px;
              padding: 0 14px;
              background: var(--bar);
              border-bottom: 1px solid var(--border);
              font-size: 13px;
            }
            .group {
              display: flex;
              align-items: center;
              gap: 10px;
              min-width: 0;
            }
            .dot {
              width: 9px;
              height: 9px;
              border-radius: 50%;
              background: var(--warn);
              flex: 0 0 auto;
            }
            .dot.ok { background: var(--ok); box-shadow: 0 0 8px rgba(48, 209, 88, 0.55); }
            .dot.err { background: var(--err); }
            select, button {
              background: #1e1e26;
              color: var(--text);
              border: 1px solid var(--border);
              border-radius: 6px;
              padding: 5px 10px;
              font-size: 12px;
              cursor: pointer;
            }
            select { max-width: 280px; }
            button:hover, select:hover { border-color: rgba(255, 255, 255, 0.28); }
            button.active {
              background: rgba(255, 79, 23, 0.2);
              border-color: var(--accent);
              color: #fff;
            }
            .meta {
              font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
              font-size: 12px;
              color: var(--muted);
              white-space: nowrap;
            }
            .badge {
              display: none;
              padding: 2px 7px;
              border-radius: 999px;
              font-size: 11px;
              font-weight: 600;
              background: rgba(255, 159, 10, 0.18);
              color: var(--warn);
              border: 1px solid rgba(255, 159, 10, 0.4);
            }
            .badge.show { display: inline-block; }
            main {
              flex: 1 1 auto;
              min-height: 0;
              display: flex;
              align-items: center;
              justify-content: center;
              padding: 8px;
              position: relative;
            }
            .frame-wrap {
              position: relative;
              max-width: 100%;
              max-height: 100%;
              display: inline-flex;
              align-items: center;
              justify-content: center;
              line-height: 0;
            }
            #feed {
              max-width: calc(100vw - 16px);
              max-height: calc(100vh - 62px);
              width: auto;
              height: auto;
              display: block;
              background: #000;
              border: 1px solid rgba(255, 255, 255, 0.2);
            }
            #feed.mirrored { transform: scaleX(-1); }
            #overlay {
              position: absolute;
              inset: 0;
              width: 100%;
              height: 100%;
              pointer-events: none;
            }
            #overlay.hidden { display: none; }
            #status-msg {
              position: absolute;
              inset: 0;
              display: flex;
              align-items: center;
              justify-content: center;
              font-size: 14px;
              color: var(--muted);
              pointer-events: none;
            }
          </style>
        </head>
        <body>
          <header>
            <div class="group">
              <span id="dot" class="dot"></span>
              <strong style="white-space:nowrap;">\(safeHost)</strong>
              <select id="camera-select" aria-label="Camera"></select>
              <button id="btn-refresh" title="Refresh camera list">&#x21bb;</button>
            </div>
            <div class="group">
              <span id="ext-badge" class="badge">EXT LOCK</span>
              <span id="meta" class="meta">:\(port)</span>
              <button id="btn-grid" class="active">Grid</button>
              <button id="btn-mirror">Mirror</button>
              <button id="btn-fs">Fullscreen</button>
            </div>
          </header>
          <main>
            <div class="frame-wrap">
              <img id="feed" alt="Live camera preview" />
              <svg id="overlay" viewBox="0 0 100 100" preserveAspectRatio="none">
                <line x1="33.333" y1="0" x2="33.333" y2="100" stroke="rgba(255,255,255,0.2)" stroke-width="0.25" vector-effect="non-scaling-stroke" />
                <line x1="66.666" y1="0" x2="66.666" y2="100" stroke="rgba(255,255,255,0.2)" stroke-width="0.25" vector-effect="non-scaling-stroke" />
                <line x1="0" y1="33.333" x2="100" y2="33.333" stroke="rgba(255,255,255,0.2)" stroke-width="0.25" vector-effect="non-scaling-stroke" />
                <line x1="0" y1="66.666" x2="100" y2="66.666" stroke="rgba(255,255,255,0.2)" stroke-width="0.25" vector-effect="non-scaling-stroke" />
                <line x1="47.5" y1="50" x2="52.5" y2="50" stroke="rgba(255,79,23,0.8)" stroke-width="0.4" vector-effect="non-scaling-stroke" />
                <line x1="50" y1="47.5" x2="50" y2="52.5" stroke="rgba(255,79,23,0.8)" stroke-width="0.4" vector-effect="non-scaling-stroke" />
              </svg>
            </div>
            <div id="status-msg">Connecting to camera...</div>
          </main>
          <script>
            const selectEl = document.getElementById('camera-select');
            const feedEl = document.getElementById('feed');
            const dotEl = document.getElementById('dot');
            const metaEl = document.getElementById('meta');
            const badgeEl = document.getElementById('ext-badge');
            const statusMsgEl = document.getElementById('status-msg');
            const overlayEl = document.getElementById('overlay');
            const btnGrid = document.getElementById('btn-grid');
            const btnMirror = document.getElementById('btn-mirror');
            const btnFs = document.getElementById('btn-fs');
            const btnRefresh = document.getElementById('btn-refresh');

            const params = new URLSearchParams(location.search);
            let selectedId = params.get('device') || '';
            let devices = [];
            let reconnectTimer = null;

            function setDot(state, msg) {
              dotEl.className = 'dot ' + (state || '');
              statusMsgEl.textContent = msg || '';
            }

            function updateMeta() {
              const d = devices.find(x => x.unique_id === selectedId);
              if (!d) {
                metaEl.textContent = ':\(port)';
                badgeEl.classList.remove('show');
                return;
              }
              const w = feedEl.naturalWidth || d.width || 0;
              const h = feedEl.naturalHeight || d.height || 0;
              metaEl.textContent = (w && h ? `${w}×${h} · ` : '') + ':\(port)';
              badgeEl.classList.toggle('show', !!d.config_locked_by_other_app);
            }

            function startStream() {
              if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
              if (!selectedId) {
                feedEl.removeAttribute('src');
                setDot('err', 'No cameras found');
                return;
              }
              setDot('', 'Opening camera...');
              const q = new URLSearchParams({ device: selectedId, t: String(Date.now()) });
              feedEl.src = '/preview?' + q.toString();
              updateMeta();
            }

            feedEl.addEventListener('load', () => {
              setDot('ok', '');
              updateMeta();
            });
            feedEl.addEventListener('error', () => {
              setDot('err', 'Camera stream disconnected — reconnecting...');
              if (!reconnectTimer) {
                reconnectTimer = setTimeout(startStream, 1500);
              }
            });

            async function refreshDevices(autoStart) {
              try {
                const res = await fetch('/devices', { cache: 'no-store' });
                const data = await res.json();
                devices = Array.isArray(data.devices) ? data.devices : [];
                const prev = selectedId;
                selectEl.innerHTML = '';
                for (const d of devices) {
                  const opt = document.createElement('option');
                  opt.value = d.unique_id;
                  opt.textContent = d.name || d.unique_id;
                  selectEl.appendChild(opt);
                }
                if (!devices.length) {
                  selectedId = '';
                  setDot('err', 'No cameras found');
                  updateMeta();
                  return;
                }
                const match = devices.find(d => d.unique_id === selectedId || d.name === selectedId);
                selectedId = match ? match.unique_id : devices[0].unique_id;
                selectEl.value = selectedId;
                updateMeta();
                if (autoStart || prev !== selectedId) {
                  startStream();
                }
              } catch (err) {
                setDot('err', 'Waiting for macos-cam server...');
              }
            }

            selectEl.addEventListener('change', () => {
              selectedId = selectEl.value;
              startStream();
            });
            btnRefresh.addEventListener('click', () => refreshDevices(true));
            btnGrid.addEventListener('click', () => {
              const on = overlayEl.classList.toggle('hidden') === false;
              btnGrid.classList.toggle('active', on);
            });
            btnMirror.addEventListener('click', () => {
              const on = feedEl.classList.toggle('mirrored');
              btnMirror.classList.toggle('active', on);
            });
            btnFs.addEventListener('click', () => {
              if (!document.fullscreenElement) {
                document.documentElement.requestFullscreen?.();
              } else {
                document.exitFullscreen?.();
              }
            });

            refreshDevices(true);
            setInterval(() => refreshDevices(false), 4000);
          </script>
        </body>
        </html>
        """
    }
}
