package com.dotfun.studio.client

import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.content.Context
import android.webkit.SslErrorHandler
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.net.http.SslError
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.Space
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import java.net.URI
import java.util.Locale
import kotlin.math.roundToInt

/** Native connection shell for controlling an existing Studio host. */
class MainActivity : AppCompatActivity() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private lateinit var discovery: StudioDiscovery
    private lateinit var root: FrameLayout
    private var webView: WebView? = null
    private var connectedUrl: String? = null
    private var connectionJob: Job? = null
    private var probeJob: Job? = null
    private var isPickerVisible = true
    private var generation = 0
    private val servers = linkedMapOf<String, StudioServer>()
    private var recentUrls: List<String> = emptyList()

    private val obsidian = Color.rgb(13, 11, 10)
    private val surface = Color.rgb(23, 19, 18)
    private val raised = Color.rgb(33, 26, 24)
    private val cream = Color.rgb(255, 251, 237)
    private val muted = Color.rgb(200, 189, 180)
    private val vermilion = Color.rgb(255, 60, 0)
    private val gold = Color.rgb(233, 207, 119)
    private val green = Color.rgb(70, 215, 161)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = obsidian
        window.navigationBarColor = obsidian
        window.decorView.systemUiVisibility = 0
        recentUrls = loadRecentUrls()
        recentUrls.forEach { url -> servers[url] = StudioServer("Recent server", url, via = "Recent") }

        discovery = StudioDiscovery(this) { discovered ->
            runOnUiThread {
                discovered.forEach { server ->
                    val old = servers[server.url]
                    servers[server.url] = server.copy(
                        online = old?.online ?: server.online,
                        label = server.label.ifBlank { old?.label ?: "Studio server" },
                        project = server.project.ifBlank { old?.project.orEmpty() }
                    )
                }
                if (isPickerVisible) renderPicker()
                probeServers(discovered)
            }
        }
        showPicker(startDiscovery = false)
    }

    override fun onStart() {
        super.onStart()
        if (isPickerVisible) {
            discovery.start()
            probeServers(servers.values.toList())
        }
    }

    override fun onStop() {
        discovery.stop()
        super.onStop()
    }

    override fun onDestroy() {
        connectionJob?.cancel()
        probeJob?.cancel()
        webView?.destroy()
        scope.cancel()
        super.onDestroy()
    }

    override fun onBackPressed() {
        if (!isPickerVisible) {
            showPicker(startDiscovery = true)
        } else {
            super.onBackPressed()
        }
    }

    private fun showPicker(startDiscovery: Boolean) {
        generation++
        connectionJob?.cancel()
        webView?.let {
            root.removeView(it)
            it.stopLoading()
            it.destroy()
        }
        webView = null
        connectedUrl = null
        isPickerVisible = true
        if (!::root.isInitialized) root = FrameLayout(this)
        root.setBackgroundColor(obsidian)
        setContentView(root)
        renderPicker()
        if (startDiscovery) {
            discovery.start()
            probeServers(servers.values.toList())
        }
    }

    private fun renderPicker() {
        if (!::root.isInitialized || !isPickerVisible) return
        root.removeAllViews()
        val scroll = ScrollView(this).apply {
            isFillViewport = true
            setBackgroundColor(obsidian)
            clipToPadding = false
            setPadding(dp(18), dp(8), dp(18), dp(28))
        }
        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(8), 0, 0)
        }
        scroll.addView(body, FrameLayout.LayoutParams(-1, -2))
        root.addView(scroll, FrameLayout.LayoutParams(-1, -1))

        body.addView(buildBrandHeader())
        body.addView(space(16))
        val status = label("CONNECT TO A STUDIO HOST", 11, muted, true).apply {
            letterSpacing = 0.12f
        }
        body.addView(status)
        body.addView(space(8))
        val hint = text(
            "The heavy mapping engine stays on the host. This client finds it on your network and opens the full touch control surface.",
            14,
            muted
        )
        hint.setLineSpacing(0f, 1.18f)
        body.addView(hint)
        body.addView(space(16))

        val discovered = servers.values.filter { it.via != "Recent" }
        val recent = servers.values.filter { it.via == "Recent" && it.url !in discovered.map { s -> s.url } }
        if (discovered.isNotEmpty()) {
            body.addView(sectionHeading("NEARBY SERVERS", "Bonjour / Wi-Fi"))
            discovered.sortedWith(compareBy(String.CASE_INSENSITIVE_ORDER) { it.label }).forEach { body.addView(serverCard(it)) }
        } else {
            body.addView(emptyDiscoveryCard())
        }
        if (recent.isNotEmpty()) {
            body.addView(space(18))
            body.addView(sectionHeading("RECENT", "Saved on this device"))
            recent.forEach { body.addView(serverCard(it)) }
        }

        body.addView(space(20))
        body.addView(sectionHeading("CONNECT BY URL", "For Tailnet or a different subnet"))
        body.addView(space(8))
        body.addView(manualUrlCard())
        body.addView(space(20))
        body.addView(text("DotFun Studio Client  •  no camera access  •  no local rendering", 12, muted))
    }

    private fun buildBrandHeader(): View {
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(2), dp(8), 0, dp(8))
        }
        val dot = text("●", 25, vermilion, true).apply {
            setPadding(0, 0, dp(7), 0)
        }
        header.addView(dot, LinearLayout.LayoutParams(-2, -2))
        val copy = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        copy.addView(text("dotfun", 22, cream, true))
        copy.addView(label("STUDIO CLIENT", 10, gold, true).apply { letterSpacing = 0.16f })
        header.addView(copy, LinearLayout.LayoutParams(0, -2, 1f))
        val refresh = ImageButton(this).apply {
            contentDescription = "Refresh nearby Studio servers"
            setImageDrawable(ContextCompat.getDrawable(context, android.R.drawable.ic_popup_sync))
            setColorFilter(cream)
            setBackgroundColor(Color.TRANSPARENT)
            setPadding(dp(12), dp(12), dp(12), dp(12))
            setOnClickListener {
                discovery.refresh()
                probeServers(servers.values.toList())
                Toast.makeText(context, "Searching for Studio hosts…", Toast.LENGTH_SHORT).show()
            }
        }
        header.addView(refresh, LinearLayout.LayoutParams(dp(52), dp(52)))
        return header
    }

    private fun emptyDiscoveryCard(): View {
        val card = cardContainer()
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        val pulse = text("◌", 27, gold, true).apply { setPadding(0, 0, dp(12), 0) }
        row.addView(pulse)
        val copy = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        copy.addView(text("Looking for Studio hosts", 15, cream, true))
        copy.addView(text("Keep the host on the same Wi-Fi, then tap refresh.", 12, muted))
        row.addView(copy, LinearLayout.LayoutParams(0, -2, 1f))
        card.addView(row)
        return card
    }

    private fun serverCard(server: StudioServer): View {
        val card = cardContainer()
        val top = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        val dot = text("●", 12, if (server.online) green else muted, true).apply { setPadding(0, 0, dp(8), 0) }
        top.addView(dot)
        val copy = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        copy.addView(text(server.label.ifBlank { "Studio server" }, 16, cream, true))
        val detail = listOfNotNull(
            server.project.takeIf { it.isNotBlank() },
            server.url,
            if (server.online) "Online" else if (server.via == "Recent") "Tap to check" else "Found on network"
        ).joinToString("  •  ")
        copy.addView(text(detail, 11, muted))
        top.addView(copy, LinearLayout.LayoutParams(0, -2, 1f))
        val connect = Button(this).apply {
            text = "OPEN"
            setTextColor(cream)
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            isAllCaps = false
            background = rounded(vermilion, 12)
            setPadding(dp(12), 0, dp(12), 0)
            minHeight = dp(40)
            minWidth = dp(72)
            setOnClickListener { connectTo(server.url, server.label) }
        }
        top.addView(connect, LinearLayout.LayoutParams(dp(78), dp(42)))
        card.addView(top)
        return card
    }

    private fun manualUrlCard(): View {
        val card = cardContainer()
        val input = EditText(this).apply {
            hint = "https://studio-host.tailnet.ts.net"
            setHintTextColor(Color.rgb(132, 120, 112))
            setTextColor(cream)
            textSize = 14f
            isSingleLine = true
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
            imeOptions = EditorInfo.IME_ACTION_GO
            setPadding(dp(14), 0, dp(14), 0)
        }
        input.background = rounded(surface, 12, Color.rgb(72, 55, 48), 1)
        val connect = Button(this).apply {
            text = "CONNECT"
            setTextColor(obsidian)
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            isAllCaps = false
            background = rounded(gold, 12)
            setPadding(dp(10), 0, dp(10), 0)
            minHeight = dp(46)
            setOnClickListener { connectFromInput(input) }
        }
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        row.addView(input, LinearLayout.LayoutParams(0, dp(48), 1f))
        row.addView(space(8, horizontal = true))
        row.addView(connect, LinearLayout.LayoutParams(dp(112), dp(48)))
        card.addView(row)
        input.setOnEditorActionListener { _, actionId, event ->
            if (actionId == EditorInfo.IME_ACTION_GO || (event?.keyCode == KeyEvent.KEYCODE_ENTER && event.action == KeyEvent.ACTION_DOWN)) {
                connectFromInput(input)
                true
            } else false
        }
        return card
    }

    private fun connectFromInput(input: EditText) {
        val normalized = StudioUrlPolicy.normalize(input.text.toString())
        if (normalized == null) {
            input.error = "Enter a Studio origin such as https://studio.example"
            return
        }
        hideKeyboard(input)
        connectTo(normalized, "Studio server")
    }

    private fun connectTo(url: String, label: String) {
        val normalized = StudioUrlPolicy.normalize(url) ?: run {
            Toast.makeText(this, "That Studio URL is not allowed", Toast.LENGTH_SHORT).show()
            return
        }
        val thisGeneration = ++generation
        connectionJob?.cancel()
        Toast.makeText(this, "Connecting to $label…", Toast.LENGTH_SHORT).show()
        connectionJob = scope.launch {
            val result = runCatching { withContext(Dispatchers.IO) { StudioProbe.getStatus(normalized) } }
            if (thisGeneration != generation) return@launch
            result.onSuccess { status ->
                servers[normalized] = StudioServer(
                    label = label.ifBlank { "Studio server" },
                    url = normalized,
                    project = status.project,
                    bootId = status.bootId,
                    via = servers[normalized]?.via ?: "Manual",
                    isLocal = StudioUrlPolicy.isPrivateHost(URI(normalized).host.orEmpty()),
                    online = true
                )
                saveRecent(normalized)
                showStudio(normalized, label)
            }.onFailure { error ->
                servers[normalized] = servers[normalized]?.copy(online = false)
                    ?: StudioServer(label, normalized, via = "Manual", online = false)
                renderPicker()
                Toast.makeText(this@MainActivity, "Could not reach Studio: ${friendlyError(error)}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun showStudio(url: String, label: String) {
        discovery.stop()
        connectedUrl = url
        isPickerVisible = false
        root.removeAllViews()

        val toolbar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(10), 0, dp(10), 0)
            setBackgroundColor(obsidian)
        }
        val switch = Button(this).apply {
            text = "SERVERS"
            textSize = 10f
            setTextColor(cream)
            typeface = Typeface.DEFAULT_BOLD
            isAllCaps = false
            background = rounded(surface, 10)
            setOnClickListener { showPicker(startDiscovery = true) }
        }
        toolbar.addView(switch, LinearLayout.LayoutParams(dp(90), dp(42)))
        val title = text(label.ifBlank { "Studio" }, 14, cream, true).apply {
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
        }
        toolbar.addView(title, LinearLayout.LayoutParams(0, -1, 1f).apply { marginStart = dp(8); marginEnd = dp(8) })
        val reload = ImageButton(this).apply {
            contentDescription = "Reload Studio"
            setImageDrawable(ContextCompat.getDrawable(context, android.R.drawable.ic_popup_sync))
            setColorFilter(gold)
            setBackgroundColor(Color.TRANSPARENT)
            setPadding(dp(10), dp(10), dp(10), dp(10))
        }
        toolbar.addView(reload, LinearLayout.LayoutParams(dp(48), dp(48)))
        root.addView(toolbar, FrameLayout.LayoutParams(-1, dp(58)))

        val progress = ProgressBar(this).apply { visibility = View.VISIBLE }
        root.addView(progress, FrameLayout.LayoutParams(dp(42), dp(42), Gravity.CENTER))
        val view = WebView(this)
        configureWebView(view, url, progress)
        webView = view
        val params = FrameLayout.LayoutParams(-1, -1).apply { topMargin = dp(58) }
        root.addView(view, params)
        reload.setOnClickListener { view.reload() }
        view.loadUrl("$url/?touch=1&client=1")
    }

    @Suppress("SetJavaScriptEnabled")
    private fun configureWebView(view: WebView, baseUrl: String, progress: ProgressBar) {
        val settings = view.settings
        settings.javaScriptEnabled = true
        settings.domStorageEnabled = true
        settings.databaseEnabled = true
        settings.mediaPlaybackRequiresUserGesture = false
        settings.allowFileAccess = false
        settings.allowContentAccess = false
        settings.mixedContentMode = WebSettings.MIXED_CONTENT_NEVER_ALLOW
        settings.userAgentString = "${settings.userAgentString} DotFunStudioClient/1.0"
        view.setBackgroundColor(obsidian)
        view.isVerticalScrollBarEnabled = false
        view.webViewClient = object : WebViewClient() {
            override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                val target = request.url
                if (target.path == "/cam") {
                    Toast.makeText(this@MainActivity, "Camera companions are installed from the Studio host.", Toast.LENGTH_LONG).show()
                    return true
                }
                if (isSameOrigin(baseUrl, target)) return false
                runCatching { startActivity(Intent(Intent.ACTION_VIEW, target)) }
                return true
            }

            override fun onPageStarted(view: WebView, url: String, favicon: android.graphics.Bitmap?) {
                progress.visibility = View.VISIBLE
            }

            override fun onPageFinished(view: WebView, url: String) {
                progress.visibility = View.GONE
            }

            override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
                if (request.isForMainFrame) {
                    progress.visibility = View.GONE
                    Toast.makeText(this@MainActivity, "Studio page failed to load. Check the server connection.", Toast.LENGTH_LONG).show()
                }
            }

            override fun onReceivedHttpError(view: WebView, request: WebResourceRequest, errorResponse: WebResourceResponse) {
                if (request.isForMainFrame && errorResponse.statusCode >= 400) {
                    progress.visibility = View.GONE
                }
            }

            override fun onReceivedSslError(view: WebView, handler: SslErrorHandler, error: SslError) {
                val host = error.url?.let { runCatching { URI(it).host }.getOrNull() }.orEmpty()
                val baseHost = runCatching { URI(baseUrl).host }.getOrNull().orEmpty()
                if (host.equals(baseHost, ignoreCase = true) && StudioUrlPolicy.isPrivateHost(host) && baseUrl.startsWith("https://", ignoreCase = true)) {
                    handler.proceed()
                } else {
                    handler.cancel()
                    Toast.makeText(this@MainActivity, "Studio TLS certificate could not be verified.", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun probeServers(items: List<StudioServer>) {
        if (items.isEmpty() || !isPickerVisible) return
        probeJob?.cancel()
        val snapshot = items.distinctBy { it.url }
        probeJob = scope.launch {
            snapshot.forEach { candidate ->
                val result = runCatching { withContext(Dispatchers.IO) { StudioProbe.getStatus(candidate.url) } }
                val old = servers[candidate.url] ?: candidate
                servers[candidate.url] = result.fold(
                    onSuccess = { status -> old.copy(project = status.project.ifBlank { old.project }, bootId = status.bootId.ifBlank { old.bootId }, online = true) },
                    onFailure = { old.copy(online = false) }
                )
                if (isPickerVisible) renderPicker()
            }
        }
    }

    private fun saveRecent(url: String) {
        recentUrls = listOf(url) + recentUrls.filterNot { it == url }
        if (recentUrls.size > 8) recentUrls = recentUrls.take(8)
        getPreferences(MODE_PRIVATE).edit().putString("recent_urls", JSONArray(recentUrls).toString()).apply()
    }

    private fun loadRecentUrls(): List<String> {
        val raw = getPreferences(MODE_PRIVATE).getString("recent_urls", null) ?: return emptyList()
        return runCatching {
            val json = JSONArray(raw)
            (0 until json.length()).mapNotNull { StudioUrlPolicy.normalize(json.optString(it)) }.distinct().take(8)
        }.getOrDefault(emptyList())
    }

    private fun isSameOrigin(base: String, target: Uri): Boolean {
        val origin = runCatching { URI(base) }.getOrNull() ?: return false
        val targetHost = target.host ?: return false
        val originPort = if (origin.port == -1) defaultPort(origin.scheme) else origin.port
        val targetPort = if (target.port == -1) defaultPort(target.scheme) else target.port
        return origin.scheme.equals(target.scheme, ignoreCase = true) &&
            origin.host.equals(targetHost, ignoreCase = true) && originPort == targetPort
    }

    private fun defaultPort(scheme: String?): Int = if (scheme.equals("https", ignoreCase = true)) 443 else 80

    private fun sectionHeading(title: String, detail: String): View {
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        row.addView(label(title, 11, gold, true).apply { letterSpacing = 0.1f }, LinearLayout.LayoutParams(0, -2, 1f))
        row.addView(text(detail, 11, muted))
        row.setPadding(dp(2), 0, dp(2), dp(6))
        return row
    }

    private fun cardContainer(): LinearLayout = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(14), dp(14), dp(14), dp(14))
        background = rounded(raised, 16)
        elevation = dp(2).toFloat()
        val params = LinearLayout.LayoutParams(-1, -2)
        params.bottomMargin = dp(8)
        layoutParams = params
    }

    private fun text(value: String, size: Int, color: Int, bold: Boolean = false): TextView = TextView(this).apply {
        text = value
        textSize = size.toFloat()
        setTextColor(color)
        typeface = if (bold) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
    }

    private fun label(value: String, size: Int, color: Int, bold: Boolean = false): TextView = text(value, size, color, bold)

    private fun rounded(fill: Int, radius: Int, stroke: Int? = null, width: Int = 0): android.graphics.drawable.GradientDrawable =
        android.graphics.drawable.GradientDrawable().apply {
            setColor(fill)
            cornerRadius = dp(radius).toFloat()
            if (stroke != null && width > 0) setStroke(dp(width), stroke)
        }

    private fun space(size: Int, horizontal: Boolean = false): Space = Space(this).apply {
        layoutParams = if (horizontal) LinearLayout.LayoutParams(dp(size), 1) else LinearLayout.LayoutParams(1, dp(size))
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).roundToInt()

    private fun hideKeyboard(view: View) {
        (getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager)?.hideSoftInputFromWindow(view.windowToken, 0)
        view.clearFocus()
    }

    private fun friendlyError(error: Throwable): String = when (error) {
        is java.net.ConnectException, is java.net.SocketTimeoutException -> "server unavailable"
        else -> error.message?.take(80) ?: "request failed"
    }
}
