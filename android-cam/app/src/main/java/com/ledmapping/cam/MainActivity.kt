package com.ledmapping.cam

import android.Manifest
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.media.AudioManager
import android.media.MediaPlayer
import android.media.ToneGenerator
import android.net.Uri
import android.net.wifi.WifiManager
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.provider.Settings
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.TextureView
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.doOnLayout
import androidx.lifecycle.Lifecycle
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.Inet4Address
import java.net.NetworkInterface
import java.net.URL
import java.security.MessageDigest
import java.security.SecureRandom
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import javax.net.ssl.HostnameVerifier
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.SSLContext
import javax.net.ssl.SSLSocketFactory
import javax.net.ssl.X509TrustManager

class MainActivity : AppCompatActivity() {

    private lateinit var texturePreview: TextureView
    private lateinit var overlay: View
    private lateinit var txtEndpoint: TextView
    private lateinit var txtStatus: TextView
    private lateinit var txtRemote: TextView
    private lateinit var txtPaint: TextView
    private lateinit var btnTouch: Button
    private lateinit var btnScan: Button
    private lateinit var btnHeatmap: Button
    private lateinit var btnUndo: Button
    private lateinit var btnFx: Button
    private lateinit var btnLedPreset: Button
    private lateinit var btnAuto: Button
    private lateinit var btnDim: Button
    private lateinit var btnUpdate: Button

    private val uiScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    @Volatile
    private var studioHostUrl: String? = null
    @Volatile
    private var lastStudioHint: StudioHostHint? = null
    @Volatile
    private var pinnedHost: String? = null
    @Volatile
    private var pinnedSslFactory: SSLSocketFactory? = null
    private var resolveHostJob: Job? = null
    @Volatile
    private var studioBusy: Boolean = false
    @Volatile
    private var studioScanning: Boolean = false
    @Volatile
    private var localBusy: Boolean = false
    @Volatile
    private var lastWorkSeq: Int? = null
    @Volatile
    private var lastCompletionSeq: Int? = null
    private var statusPollJob: Job? = null
    private var activePlayer: MediaPlayer? = null

    private val cameraSettings = CameraSettings()
    private var cameraController: CameraController? = null
    private var httpServer: CameraHttpServer? = null
    private var beacon: DiscoveryBeacon? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var dimmed = false
    @Volatile
    private var paintHolding = false
    private var uiRotationDeg = 0

    private val preferredHttpPort = 8788
    private var activeHttpPort = 8788

    private val deviceId: String by lazy {
        val aid = Settings.Secure.getString(contentResolver, Settings.Secure.ANDROID_ID) ?: "unknown"
        "android:${Build.MODEL.replace(" ", "_")}-${aid.take(6)}"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        texturePreview = findViewById(R.id.texturePreview)
        overlay = findViewById(R.id.overlay)
        txtEndpoint = findViewById(R.id.txtEndpoint)
        txtStatus = findViewById(R.id.txtStatus)
        txtRemote = findViewById(R.id.txtRemote)
        txtPaint = findViewById(R.id.txtPaint)
        btnTouch = findViewById(R.id.btnTouch)
        btnScan = findViewById(R.id.btnScan)
        btnHeatmap = findViewById(R.id.btnHeatmap)
        btnUndo = findViewById(R.id.btnUndo)
        btnFx = findViewById(R.id.btnFx)
        btnLedPreset = findViewById(R.id.btnLedPreset)
        btnAuto = findViewById(R.id.btnAuto)
        btnDim = findViewById(R.id.btnDim)
        btnUpdate = findViewById(R.id.btnUpdate)

        btnScan.setOnClickListener { it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY); triggerRemoteScan() }
        btnTouch.setOnClickListener { openTouchWorkspace() }
        btnHeatmap.setOnClickListener {
            it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
            if (paintHolding) triggerRemoteAction("/api/map/paint-coverage/stop", null, "Paint stopped")
            else triggerRemoteAction("/api/map/paint-coverage", null, "Paint on")
        }
        btnUndo.setOnClickListener { it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY); triggerRemoteAction("/api/rounds/undo-last", null, "Undid last round") }
        btnFx.setOnClickListener { it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY); triggerRemoteAction("/api/effects/toggle", null, "Toggled 3D FX") }
        btnLedPreset.setOnClickListener { it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY); cameraController?.applyLedScanPreset() }
        btnAuto.setOnClickListener { it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY); cameraController?.applyAutoPreset() }
        btnDim.setOnClickListener { it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY); toggleDim() }
        btnUpdate.setOnClickListener { it.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY); downloadAndInstallUpdate() }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 1001)
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != 1001) return
        if (grantResults.firstOrNull() != PackageManager.PERMISSION_GRANTED) {
            txtStatus.text = "Camera permission required!"
        } else if (cameraController == null && lifecycle.currentState == Lifecycle.State.RESUMED) {
            startServices()
        }
    }

    private fun startServices() {
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        acquireLocks()
        val controller = CameraController(this, texturePreview, cameraSettings) { msg ->
            runOnUiThread {
                txtStatus.text = msg
                applyUiRotation(cameraController?.deviceOrientationDeg ?: 0)
            }
        }
        cameraController = controller
        controller.start()

        val server = CameraHttpServer(
            preferredHttpPort,
            controller,
            infoProvider = { controller.buildInfoJson(deviceId, getLocalIp(), activeHttpPort, getBatteryPct()) },
            onHostDiscovered = { hint ->
                runOnUiThread {
                    if (cameraController === controller && (lastStudioHint != hint || (studioHostUrl == null && resolveHostJob?.isActive != true))) {
                        lastStudioHint = hint
                        resolveAndConnectStudio(hint)
                    }
                }
            }
        )
        httpServer = server
        activeHttpPort = server.start()

        val safeName = "ledcam-${Build.MODEL.replace(Regex("[^A-Za-z0-9-]"), "").take(16)}"
        val disc = DiscoveryBeacon(this, safeName, activeHttpPort) {
            JSONObject().apply {
                put("type", "ledcam_beacon")
                put("id", deviceId)
                put("name", "${Build.MANUFACTURER} ${Build.MODEL}".trim())
                put("model", Build.MODEL)
                put("ip", getLocalIp())
                put("port", activeHttpPort)
                put("hardware_level", controller.hardwareLevelName)
                put("battery", getBatteryPct())
                put("api_level", Build.VERSION.SDK_INT)
            }
        }
        beacon = disc
        disc.start()
        lastStudioHint?.let { resolveAndConnectStudio(it) }

        val ip = getLocalIp()
        txtEndpoint.text = "http://$ip:$activeHttpPort  ($deviceId)"
    }

    // The Activity stays portrait-locked for the camera pipeline. Only the controls overlay turns upright.
    private fun applyUiRotation(deg: Int) {
        if (deg == uiRotationDeg) return
        uiRotationDeg = deg
        val root = overlay.parent as View
        root.doOnLayout {
            val swap = uiRotationDeg % 180 != 0
            overlay.layoutParams = FrameLayout.LayoutParams(
                if (swap) root.height else root.width,
                if (swap) root.width else root.height,
                Gravity.CENTER
            )
            overlay.rotation = -uiRotationDeg.toFloat()
        }
    }

    private fun setPaintHolding(on: Boolean) {
        if (on == paintHolding) return
        paintHolding = on
        runOnUiThread {
            btnHeatmap.backgroundTintList = ColorStateList.valueOf(if (on) 0xFF15803D.toInt() else 0xFF26211E.toInt())
            btnHeatmap.text = if (on) "Stop Paint" else "Paint"
            txtPaint.visibility = if (on) View.VISIBLE else View.GONE
        }
    }

    private fun toggleDim() {
        dimmed = !dimmed
        val lp = window.attributes
        lp.screenBrightness = if (dimmed) 0.02f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
        window.attributes = lp
        btnDim.text = if (dimmed) "Bright" else "Dim"
    }

    private fun acquireLocks() {
        try {
            val pm = getSystemService(POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "LEDMapCam::ScanLock").apply {
                acquire(6 * 60 * 60 * 1000L) // up to 6 hours
            }
            val wm = applicationContext.getSystemService(WIFI_SERVICE) as WifiManager
            @Suppress("DEPRECATION")
            wifiLock = wm.createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "LEDMapCam::WifiLock").apply {
                acquire()
            }
        } catch (_: Throwable) {
        }
    }

    private fun getLocalIp(): String {
        var nonTunFallback: String? = null
        var tunFallback: String? = null
        try {
            val ifaces = NetworkInterface.getNetworkInterfaces()
            while (ifaces.hasMoreElements()) {
                val iface = ifaces.nextElement()
                if (!iface.isUp || iface.isLoopback) continue
                val name = iface.name.lowercase()
                val addrs = iface.inetAddresses
                while (addrs.hasMoreElements()) {
                    val addr = addrs.nextElement()
                    if (addr is Inet4Address && !addr.isLoopbackAddress) {
                        val ip = addr.hostAddress ?: continue
                        if (name.startsWith("wlan") || name.startsWith("eth")) {
                            return ip
                        }
                        if (name.startsWith("tun")) {
                            if (tunFallback == null) tunFallback = ip
                        } else if (nonTunFallback == null) {
                            nonTunFallback = ip
                        }
                    }
                }
            }
        } catch (_: Throwable) {
        }
        return nonTunFallback ?: tunFallback ?: "127.0.0.1"
    }

    private fun getBatteryPct(): Int {
        val intent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)) ?: return -1
        val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
        val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, 100)
        return if (level >= 0 && scale > 0) (level * 100) / scale else -1
    }

    private fun updateUiBusyState() {
        runOnUiThread {
            val locked = studioBusy || studioScanning || localBusy
            val btns = listOf(btnScan, btnHeatmap, btnUndo, btnFx, btnLedPreset, btnAuto, btnUpdate, btnTouch)
            for (b in btns) {
                b.isEnabled = !locked
                b.alpha = if (locked) 0.35f else 1.0f
            }
            // While a scan runs, the scan button stays live and cancels it.
            if (studioScanning) {
                btnScan.isEnabled = true
                btnScan.alpha = 1.0f
            }
            btnScan.text = if (studioScanning) "Cancel scan" else "Scan round"
        }
    }

    private fun playRawVoiceClip(resId: Int, fallbackTone: Boolean = true) {
        runOnUiThread {
            try {
                activePlayer?.let {
                    try { it.stop() } catch (_: Throwable) {}
                    try { it.release() } catch (_: Throwable) {}
                }
                activePlayer = null
                val mp = MediaPlayer.create(this, resId)
                if (mp != null) {
                    activePlayer = mp
                    mp.setOnCompletionListener { player ->
                        try { player.release() } catch (_: Throwable) {}
                        if (activePlayer === player) activePlayer = null
                    }
                    mp.setOnErrorListener { player, _, _ ->
                        try { player.release() } catch (_: Throwable) {}
                        if (activePlayer === player) activePlayer = null
                        true
                    }
                    mp.start()
                    txtRemote.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                    return@runOnUiThread
                }
            } catch (_: Throwable) {
            }
            if (fallbackTone) {
                playToneFallback(isError = false)
            }
        }
    }

    private fun playToneFallback(isError: Boolean) {
        uiScope.launch {
            try {
                val tg = ToneGenerator(AudioManager.STREAM_NOTIFICATION, 100)
                try {
                    if (isError) {
                        tg.startTone(ToneGenerator.TONE_PROP_NACK, 260)
                        delay(340)
                    } else {
                        tg.startTone(ToneGenerator.TONE_PROP_ACK, 180)
                        delay(220)
                        tg.startTone(ToneGenerator.TONE_PROP_BEEP2, 240)
                        delay(300)
                    }
                } finally {
                    tg.release()
                }
            } catch (_: Throwable) {
            }
        }
        runOnUiThread {
            txtRemote.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
        }
    }

    private fun playDoneChime(isError: Boolean) {
        if (isError) {
            playToneFallback(isError = true)
        } else {
            playRawVoiceClip(R.raw.scan_complete, fallbackTone = true)
        }
    }

    private data class StudioCandidate(
        val url: String,
        val isFallback: Boolean,
        val pinnedHost: String? = null,
        val sslFactory: SSLSocketFactory? = null
    )

    private fun formatHostForUrl(ip: String): String {
        return if (ip.contains(':') && !ip.startsWith("[")) "[$ip]" else ip
    }

    private fun buildPinnedSslFactory(expectedSha256: String): SSLSocketFactory {
        val tm = object : X509TrustManager {
            override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) {}
            override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                val leaf = chain?.firstOrNull() ?: throw CertificateException("Empty certificate chain")
                val digest = MessageDigest.getInstance("SHA-256").digest(leaf.encoded)
                val actualHex = digest.joinToString("") { "%02x".format(it) }
                if (!actualHex.equals(expectedSha256, ignoreCase = true)) {
                    throw CertificateException("Studio LAN cert fingerprint mismatch")
                }
            }
            override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
        }
        return SSLContext.getInstance("TLS").apply {
            init(null, arrayOf(tm), SecureRandom())
        }.socketFactory
    }

    private fun openStudioConnection(
        urlStr: String,
        connectTimeoutMs: Int,
        readTimeoutMs: Int,
        overrideSslHost: String? = pinnedHost,
        overrideSslFactory: SSLSocketFactory? = pinnedSslFactory
    ): HttpURLConnection {
        val parsed = URL(urlStr)
        val conn = (parsed.openConnection() as HttpURLConnection).apply {
            connectTimeout = connectTimeoutMs
            readTimeout = readTimeoutMs
        }
        if (conn is HttpsURLConnection && overrideSslFactory != null && overrideSslHost != null && parsed.host == overrideSslHost) {
            conn.sslSocketFactory = overrideSslFactory
            conn.hostnameVerifier = HostnameVerifier { hostname, _ -> hostname == overrideSslHost }
        }
        return conn
    }

    private fun resolveAndConnectStudio(hint: StudioHostHint) {
        resolveHostJob?.cancel()
        resolveHostJob = uiScope.launch {
            val candidates = mutableListOf(StudioCandidate(hint.primaryUrl, isFallback = false))
            val peerIp = hint.peerIp
            if (!peerIp.isNullOrBlank()) {
                val urlHost = formatHostForUrl(peerIp)
                val lanPort = hint.lanHttpsPort
                val certSha = hint.certSha256
                if (lanPort != null && certSha != null) {
                    val lanHttpsUrl = "https://$urlHost:$lanPort"
                    if (lanHttpsUrl != hint.primaryUrl) {
                        candidates.add(
                            StudioCandidate(
                                url = lanHttpsUrl,
                                isFallback = true,
                                pinnedHost = peerIp,
                                sslFactory = buildPinnedSslFactory(certSha)
                            )
                        )
                    }
                }
                val lanHttpUrl = "http://$urlHost:8780"
                if (lanHttpUrl != hint.primaryUrl && CameraHttpServer.isValidStudioHostUrl(lanHttpUrl)) {
                    candidates.add(StudioCandidate(url = lanHttpUrl, isFallback = true))
                }
            }

            var firstError: String? = null
            for (cand in candidates) {
                if (!isActive) return@launch
                try {
                    val conn = openStudioConnection(
                        "${cand.url}/api/status",
                        connectTimeoutMs = 2000,
                        readTimeoutMs = 2500,
                        overrideSslHost = cand.pinnedHost,
                        overrideSslFactory = cand.sslFactory
                    )
                    val code = conn.responseCode
                    conn.disconnect()
                    if (code in 200..299) {
                        // Serialize the reconnect with onStop so a stale result
                        // cannot restart polling while the camera is paused.
                        withContext(Dispatchers.Main) {
                            pinnedHost = cand.pinnedHost
                            pinnedSslFactory = cand.sslFactory
                            val changed = studioHostUrl != cand.url
                            studioHostUrl = cand.url
                            txtRemote.setTextColor(0xFF4ADE80.toInt())
                            txtRemote.text = if (cand.isFallback) {
                                "Connected to Studio (LAN): ${cand.url}"
                            } else {
                                "Connected to Studio: ${cand.url}"
                            }
                            if (changed || statusPollJob?.isActive != true) {
                                checkForUpdate(cand.url)
                                startStatusPolling(cand.url)
                            }
                        }
                        return@launch
                    }
                    if (firstError == null) firstError = "HTTP $code"
                } catch (t: Throwable) {
                    if (firstError == null) firstError = t.message ?: t.javaClass.simpleName
                }
            }

            withContext(Dispatchers.Main) {
                studioHostUrl = null
                pinnedHost = null
                pinnedSslFactory = null
                statusPollJob?.cancel()
                if (!localBusy) {
                    txtRemote.setTextColor(0xFFF87171.toInt())
                    txtRemote.text = "Studio unreachable (${firstError ?: "network error"}) — enable Tailscale or use --lan-cam"
                }
            }
        }
    }

    private fun readStatus(host: String): JSONObject {
        val conn = openStudioConnection("$host/api/status", connectTimeoutMs = 2000, readTimeoutMs = 2500)
        return try {
            JSONObject(conn.inputStream.bufferedReader().use { it.readText() })
        } finally {
            conn.disconnect()
        }
    }

    private fun openTouchWorkspace() {
        if (studioBusy || studioScanning || localBusy) return
        val host = studioHostUrl
        if (host == null) {
            txtRemote.text = "Connect to Studio to open Touch workspace."
            return
        }
        localBusy = true
        updateUiBusyState()
        val controller = cameraController
        uiScope.launch {
            // A scan can start on another device between status polls.
            val status = runCatching { readStatus(host) }.getOrNull()
            runOnUiThread {
                localBusy = false
                updateUiBusyState()
                if (lifecycle.currentState != Lifecycle.State.RESUMED || cameraController !== controller ||
                    host != studioHostUrl || studioBusy || studioScanning) return@runOnUiThread
                if (status == null || status.optBoolean("busy", true) || status.optBoolean("scanning", true)) {
                    txtRemote.text = "Open Touch when Studio is connected and idle."
                    return@runOnUiThread
                }
                try {
                    startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("$host/?touch=1")))
                    stopServices()
                } catch (_: ActivityNotFoundException) {
                    txtRemote.text = "No browser available to open Studio."
                }
            }
        }
    }

    private fun startStatusPolling(host: String) {
        statusPollJob?.cancel()
        statusPollJob = uiScope.launch {
            var consecutiveFailures = 0
            while (isActive) {
                try {
                    val obj = readStatus(host)
                    if (!isActive) return@launch
                    if (obj.has("busy")) {
                        consecutiveFailures = 0
                        val busy = obj.optBoolean("busy", false)
                        val scanning = obj.optBoolean("scanning", false)
                        val pct = obj.optInt("pct", 0)
                        val msg = obj.optString("message", "")
                        val task = obj.optString("task", "")
                        val workSeq = obj.optInt("work_seq", 0)
                        val seq = obj.optInt("completion_seq", 0)
                        val doneStatus = obj.optString("last_completion_status", "ok")
                        val doneMsg = obj.optString("last_completion_message", "")

                        studioBusy = busy
                        studioScanning = scanning
                        updateUiBusyState()
                        setPaintHolding(obj.optBoolean("paint_holding", false))

                        val prevWork = lastWorkSeq
                        if (prevWork == null) {
                            lastWorkSeq = workSeq
                        } else if (workSeq > prevWork) {
                            lastWorkSeq = workSeq
                            if (busy && (scanning || task == "scan")) {
                                playRawVoiceClip(R.raw.scan_started, fallbackTone = false)
                            }
                        }

                        if (busy) {
                            val pctStr = if (pct > 0) " ($pct%)" else ""
                            val label = if (scanning || task == "scan") {
                                "⚠ Scanning in progress — do not move cameras$pctStr" + if (msg.isNotEmpty()) " · $msg" else ""
                            } else {
                                "⏳ Working$pctStr: " + msg.ifEmpty { task.ifEmpty { "Studio busy..." } }
                            }
                            runOnUiThread {
                                txtRemote.setTextColor(0xFFFDE68A.toInt())
                                txtRemote.text = label
                            }
                        } else {
                            val prev = lastCompletionSeq
                            if (prev == null) {
                                lastCompletionSeq = seq
                            } else if (seq > prev) {
                                lastCompletionSeq = seq
                                val isErr = doneStatus == "error"
                                runOnUiThread {
                                    txtRemote.setTextColor(if (isErr) 0xFFF87171.toInt() else 0xFF4ADE80.toInt())
                                    if (doneMsg.isNotEmpty()) {
                                        txtRemote.text = (if (isErr) "⚠ " else "✓ ") + doneMsg
                                    }
                                }
                                playDoneChime(isErr)
                            }
                        }
                    } else {
                        consecutiveFailures++
                    }
                } catch (_: Throwable) {
                    consecutiveFailures++
                }
                if (!isActive) return@launch
                if (consecutiveFailures >= 3) {
                    if (!localBusy) {
                        runOnUiThread {
                            txtRemote.setTextColor(0xFFFDE68A.toInt())
                            txtRemote.text = "Studio connection lost — reconnecting..."
                        }
                    }
                    withContext(Dispatchers.Main) {
                        lastStudioHint?.let { resolveAndConnectStudio(it) }
                    }
                    return@launch
                }
                delay(1000L)
            }
        }
    }

    private fun triggerRemoteScan() {
        if (studioScanning) {
            val cancelHost = studioHostUrl ?: return
            uiScope.launch { try { postJson("$cancelHost/api/scan/cancel", "{}") } catch (_: Throwable) {} }
            return
        }
        if (studioBusy || localBusy) return
        val host = studioHostUrl
        if (host == null) {
            txtRemote.text = "Not linked to Studio yet — wait 2s or tap Refresh Fleet"
            return
        }
        localBusy = true
        updateUiBusyState()
        txtRemote.setTextColor(0xFFFDE68A.toInt())
        txtRemote.text = "⚡ Locking AE & scanning all cameras..."
        uiScope.launch {
            try {
                // Ensure all cameras are locked for LEDs, then run a fast Ternary ECC scan!
                postJson("$host/api/cameras/lock-all", "{}")
                val body = JSONObject().apply {
                    put("mode", "ternary_ecc")
                    put("brightness", 165)
                    put("settle_ms", 140)
                    put("paint_after_scan", true)
                }.toString()
                val resp = postJson("$host/api/scan/start", body, timeoutMs = 240_000)
                val summary = resp.optString("summary_text", "Scan complete!")
                if (resp.has("paint_holding")) setPaintHolding(resp.getBoolean("paint_holding"))
                runOnUiThread {
                    txtRemote.setTextColor(0xFF4ADE80.toInt())
                    txtRemote.text = "✓ $summary"
                }
            } catch (t: Throwable) {
                runOnUiThread {
                    txtRemote.setTextColor(0xFFF87171.toInt())
                    txtRemote.text = "Scan error: ${t.message}"
                }
            } finally {
                localBusy = false
                updateUiBusyState()
            }
        }
    }

    private fun triggerRemoteAction(path: String, jsonBody: String?, fallbackMsg: String) {
        if (studioBusy || localBusy) return
        val host = studioHostUrl
        if (host == null) {
            txtRemote.text = "Not linked to Studio yet"
            return
        }
        localBusy = true
        updateUiBusyState()
        txtRemote.setTextColor(0xFFFDE68A.toInt())
        txtRemote.text = "Working ($path)..."
        uiScope.launch {
            try {
                val resp = postJson("$host$path", jsonBody ?: "{}", timeoutMs = 120_000)
                val msg = resp.optString("summary_text", fallbackMsg)
                if (resp.has("holding")) setPaintHolding(resp.optBoolean("holding"))
                runOnUiThread {
                    txtRemote.setTextColor(0xFF4ADE80.toInt())
                    txtRemote.text = "✓ $msg"
                }
            } catch (t: Throwable) {
                runOnUiThread {
                    txtRemote.setTextColor(0xFFF87171.toInt())
                    txtRemote.text = "Error: ${t.message}"
                }
            } finally {
                localBusy = false
                updateUiBusyState()
            }
        }
    }

    private fun postJson(urlStr: String, body: String, timeoutMs: Int = 10_000): JSONObject {
        val conn = openStudioConnection(urlStr, connectTimeoutMs = 5000, readTimeoutMs = timeoutMs).apply {
            requestMethod = "POST"
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
        }
        conn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val text = stream?.bufferedReader()?.readText() ?: "{}"
        conn.disconnect()
        if (code !in 200..299) {
            val detail = try { JSONObject(text).optString("detail", text) } catch (_: Throwable) { text }
            throw RuntimeException("HTTP $code: $detail")
        }
        return try { JSONObject(text) } catch (_: Throwable) { JSONObject() }
    }

    private fun checkForUpdate(host: String) {
        uiScope.launch {
            try {
                val conn = openStudioConnection("$host/api/apk-version", connectTimeoutMs = 3000, readTimeoutMs = 3000)
                val text = conn.inputStream.bufferedReader().readText()
                conn.disconnect()
                val obj = JSONObject(text)
                val serverBuild = obj.optString("build_id", "")
                val prefs = getSharedPreferences("ledmap_update", MODE_PRIVATE)
                val lastInstalled = prefs.getString("last_build_id", "") ?: ""
                if (serverBuild.isNotEmpty() && lastInstalled.isNotEmpty() && serverBuild != lastInstalled) {
                    runOnUiThread {
                        btnUpdate.text = "⬆ Update!"
                        btnUpdate.setBackgroundColor(0xFFD97706.toInt())
                    }
                } else if (serverBuild.isNotEmpty() && lastInstalled.isEmpty()) {
                    prefs.edit().putString("last_build_id", serverBuild).apply()
                }
            } catch (_: Throwable) {
            }
        }
    }

    private fun downloadAndInstallUpdate() {
        val host = studioHostUrl
        if (host == null) {
            txtRemote.text = "Not linked to Studio yet — wait 2s"
            return
        }
        btnUpdate.isEnabled = false
        txtRemote.text = "Downloading latest APK over Wi-Fi..."
        uiScope.launch {
            try {
                // Record server build_id before launching installer
                try {
                    val vConn = openStudioConnection("$host/api/apk-version", connectTimeoutMs = 3000, readTimeoutMs = 3000)
                    val vObj = JSONObject(vConn.inputStream.bufferedReader().readText())
                    vConn.disconnect()
                    val bid = vObj.optString("build_id", "")
                    if (bid.isNotEmpty()) {
                        getSharedPreferences("ledmap_update", MODE_PRIVATE)
                            .edit().putString("last_build_id", bid).apply()
                    }
                } catch (_: Throwable) {
                }

                val apkFile = File(cacheDir, "ledmap-cam-update.apk")
                val conn = openStudioConnection("$host/download/ledmap-cam.apk", connectTimeoutMs = 5000, readTimeoutMs = 20_000)
                conn.inputStream.use { input ->
                    apkFile.outputStream().use { output -> input.copyTo(output) }
                }
                conn.disconnect()

                val apkUri = FileProvider.getUriForFile(
                    this@MainActivity,
                    "${packageName}.fileprovider",
                    apkFile
                )
                val installIntent = Intent(Intent.ACTION_VIEW).apply {
                    setDataAndType(apkUri, "application/vnd.android.package-archive")
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                runOnUiThread {
                    txtRemote.text = "Tap Update in installer prompt!"
                    btnUpdate.isEnabled = true
                    startActivity(installIntent)
                }
            } catch (t: Throwable) {
                runOnUiThread {
                    txtRemote.text = "Update failed: ${t.message}"
                    btnUpdate.isEnabled = true
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return
        if (cameraController != null) {
            txtEndpoint.text = "http://${getLocalIp()}:$activeHttpPort  ($deviceId)"
            cameraController?.ensureCameraOpen()
        } else {
            startServices()
        }
    }

    override fun onStop() {
        stopServices()
        super.onStop()
    }

    private fun stopServices() {
        if (cameraController == null) return
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        resolveHostJob?.cancel()
        statusPollJob?.cancel()
        studioHostUrl = null
        activePlayer?.let {
            try { it.stop() } catch (_: Throwable) {}
            try { it.release() } catch (_: Throwable) {}
        }
        activePlayer = null
        beacon?.stop()
        httpServer?.stop()
        cameraController?.stop()
        cameraController = null
        beacon = null
        httpServer = null
        try {
            if (wakeLock?.isHeld == true) wakeLock?.release()
            if (wifiLock?.isHeld == true) wifiLock?.release()
        } catch (_: Throwable) {
        }
    }

    override fun onDestroy() {
        uiScope.cancel()
        super.onDestroy()
    }
}
