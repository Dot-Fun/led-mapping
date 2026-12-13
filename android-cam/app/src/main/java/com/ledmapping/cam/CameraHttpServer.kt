package com.ledmapping.cam

import kotlinx.coroutines.*
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.OutputStream
import java.net.Inet6Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URI

data class StudioHostHint(
    val primaryUrl: String,
    val peerIp: String?,
    val lanHttpsPort: Int?,
    val certSha256: String?
)

class CameraHttpServer(
    private val preferredPort: Int,
    private val controller: CameraController,
    private val infoProvider: () -> JSONObject,
    private val onHostDiscovered: (StudioHostHint) -> Unit = {}
) {
    companion object {
        private const val MAX_STUDIO_HOST_URL_LENGTH = 256
        private val DNS_LABEL_REGEX = Regex("^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

        fun shouldRejectOrigin(originHeader: String?): Boolean {
            return !originHeader.isNullOrBlank()
        }

        fun isValidStudioHostUrl(url: String): Boolean {
            return normalizeStudioHostUrl(url) != null
        }

        fun normalizeStudioHostUrl(url: String): String? {
            if (url.isEmpty() || url.length > MAX_STUDIO_HOST_URL_LENGTH) return null
            if (url.any { it.isWhitespace() || it.code < 0x20 || it.code == 0x7F }) return null
            if (url.contains('?') || url.contains('#')) return null

            val uri = try {
                URI(url)
            } catch (_: Throwable) {
                return null
            }

            val scheme = uri.scheme?.lowercase() ?: return null
            if (scheme != "http" && scheme != "https") return null

            if (uri.rawUserInfo != null || uri.userInfo != null) return null
            val rawAuthority = uri.rawAuthority ?: return null
            if (rawAuthority.contains('@') || rawAuthority.endsWith(':')) return null

            val rawHost = uri.host ?: return null
            if (rawHost.isEmpty()) return null

            if (uri.port != -1 && uri.port !in 1..65535) return null

            val rawPath = uri.rawPath ?: ""
            if (rawPath.isNotEmpty() && rawPath != "/") return null
            if (uri.rawQuery != null || uri.rawFragment != null) return null

            val isBracketedIpv6 = rawHost.startsWith("[") && rawHost.endsWith("]")
            val host = if (isBracketedIpv6) rawHost.substring(1, rawHost.length - 1) else rawHost
            val lowerHost = host.lowercase()

            val hostAllowed = if (scheme == "https") {
                isValidHost(lowerHost, isBracketedIpv6)
            } else {
                isAllowedCleartextStudioHost(lowerHost, isBracketedIpv6)
            }
            if (!hostAllowed) return null

            return if (url.endsWith("/")) url.dropLast(1) else url
        }

        private fun isValidHost(lowerHost: String, isBracketedIpv6: Boolean): Boolean {
            if (isBracketedIpv6) {
                return isValidIpv6Literal(lowerHost)
            }
            if (parseStrictIpv4(lowerHost) != null) return true
            if (lowerHost.split('.').all { it.isNotEmpty() && it.all(Char::isDigit) }) return false
            return isValidDnsHostname(lowerHost)
        }

        private fun isAllowedCleartextStudioHost(lowerHost: String, isBracketedIpv6: Boolean): Boolean {
            if (isBracketedIpv6) {
                return isIpv6Loopback(lowerHost)
            }
            if (lowerHost == "localhost") return true
            if (lowerHost.endsWith(".local") && lowerHost.length > ".local".length) {
                return isValidDnsHostname(lowerHost)
            }
            val octets = parseStrictIpv4(lowerHost) ?: return false
            val a = octets[0]
            val b = octets[1]
            return a == 10 ||
                (a == 172 && b in 16..31) ||
                (a == 192 && b == 168) ||
                (a == 100 && b in 64..127) ||
                a == 127
        }

        private fun parseStrictIpv4(host: String): IntArray? {
            val parts = host.split('.')
            if (parts.size != 4) return null
            val out = IntArray(4)
            for (i in 0..3) {
                val p = parts[i]
                if (p.isEmpty() || p.length > 3) return null
                if (p.length > 1 && p[0] == '0') return null
                if (!p.all { it in '0'..'9' }) return null
                val v = p.toIntOrNull() ?: return null
                if (v !in 0..255) return null
                out[i] = v
            }
            return out
        }

        private fun isValidDnsHostname(lowerHost: String): Boolean {
            if (lowerHost.isEmpty() || lowerHost.length > 253) return false
            val labels = lowerHost.split('.')
            if (labels.any { it.isEmpty() || !DNS_LABEL_REGEX.matches(it) }) return false
            if (labels.size > 1 && labels.last().all { it in '0'..'9' }) return false
            if (labels.size == 1 && labels[0].all { it in '0'..'9' }) return false
            return true
        }

        private fun isValidIpv6Literal(lowerHost: String): Boolean {
            if (!lowerHost.contains(':')) return false
            if (!lowerHost.all { it in '0'..'9' || it in 'a'..'f' || it == ':' }) return false
            return try {
                InetAddress.getByName(lowerHost) is Inet6Address
            } catch (_: Throwable) {
                false
            }
        }

        private fun isIpv6Loopback(lowerHost: String): Boolean {
            if (!lowerHost.contains(':')) return false
            if (!lowerHost.all { it in '0'..'9' || it in 'a'..'f' || it == ':' }) return false
            return try {
                val addr = InetAddress.getByName(lowerHost)
                addr is Inet6Address && addr.isLoopbackAddress
            } catch (_: Throwable) {
                false
            }
        }
    }
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var serverSocket: ServerSocket? = null
    private var acceptThread: Thread? = null
    @Volatile
    private var running = false
    @Volatile
    var boundPort: Int = preferredPort
        private set

    fun start(): Int {
        val server = bindWithFallback()
        serverSocket = server
        boundPort = server.localPort
        running = true
        // Dedicated accept thread + supervised per-client coroutines so a dropped /preview
        // or timed-out socket can NEVER cancel the accept loop and wedge port 8788.
        val t = Thread({
            while (running) {
                try {
                    val client = server.accept()
                    scope.launch {
                        try {
                            handleClient(client)
                        } catch (_: Throwable) {
                            try {
                                client.close()
                            } catch (_: Throwable) {
                            }
                        }
                    }
                } catch (_: Throwable) {
                    if (!running) break
                }
            }
        }, "ledcam-http-accept").apply {
            isDaemon = true
            start()
        }
        acceptThread = t
        return boundPort
    }

    private fun bindWithFallback(): ServerSocket {
        for (p in preferredPort..(preferredPort + 10)) {
            try {
                return ServerSocket().apply {
                    reuseAddress = true
                    bind(InetSocketAddress(p))
                }
            } catch (_: Throwable) {
            }
        }
        return ServerSocket().apply {
            reuseAddress = true
            bind(InetSocketAddress(0))
        }
    }

    fun stop() {
        running = false
        try {
            serverSocket?.close()
        } catch (_: Throwable) {
        }
        scope.cancel()
    }

    private suspend fun handleClient(socket: Socket) {
        socket.use { sock ->
            sock.soTimeout = 10_000
            val input = BufferedInputStream(sock.getInputStream())
            val output = sock.getOutputStream()

            val headerBytes = readUntilHeadersEnd(input) ?: return
            val headerStr = String(headerBytes, Charsets.UTF_8)
            val lines = headerStr.split("\r\n")
            val requestLine = lines.firstOrNull() ?: return
            val parts = requestLine.split(" ")
            if (parts.size < 2) return
            val method = parts[0]
            val fullPath = parts[1]
            val path = fullPath.substringBefore("?")

            var contentLength = 0
            var rejectOrigin = false
            var studioHostCandidate: String? = null
            var studioLanPort: Int? = null
            var studioCertSha256: String? = null
            for (line in lines.drop(1)) {
                val idx = line.indexOf(':')
                if (idx > 0) {
                    val hName = line.substring(0, idx).trim()
                    val hVal = line.substring(idx + 1).trim()
                    if (hName.equals("Content-Length", ignoreCase = true)) {
                        contentLength = hVal.toIntOrNull() ?: 0
                    } else if (hName.equals("Origin", ignoreCase = true)) {
                        if (shouldRejectOrigin(hVal)) {
                            rejectOrigin = true
                        }
                    } else if (hName.equals("X-Studio-Host", ignoreCase = true)) {
                        studioHostCandidate = hVal
                    } else if (hName.equals("X-Studio-Lan-Port", ignoreCase = true)) {
                        studioLanPort = hVal.toIntOrNull()?.takeIf { it in 1..65535 }
                    } else if (hName.equals("X-Studio-Cert-Sha256", ignoreCase = true)) {
                        val cleaned = hVal.lowercase()
                        if (cleaned.length == 64 && cleaned.all { it in '0'..'9' || it in 'a'..'f' }) {
                            studioCertSha256 = cleaned
                        }
                    }
                }
            }

            if (rejectOrigin) {
                writeJson(output, 403, JSONObject().put("error", "Cross-origin requests are not allowed"))
                return
            }

            studioHostCandidate?.let { raw ->
                normalizeStudioHostUrl(raw)?.let { normalized ->
                    val peerAddr = sock.inetAddress
                    val peerIp = if (peerAddr != null && !peerAddr.isLoopbackAddress) {
                        peerAddr.hostAddress?.substringBefore('%')
                    } else {
                        null
                    }
                    onHostDiscovered(
                        StudioHostHint(
                            primaryUrl = normalized,
                            peerIp = peerIp,
                            lanHttpsPort = studioLanPort,
                            certSha256 = studioCertSha256
                        )
                    )
                }
            }

            val bodyStr = if (contentLength > 0 && contentLength < 1_000_000) {
                val buf = ByteArray(contentLength)
                var readTotal = 0
                while (readTotal < contentLength) {
                    val n = input.read(buf, readTotal, contentLength - readTotal)
                    if (n <= 0) break
                    readTotal += n
                }
                String(buf, 0, readTotal, Charsets.UTF_8)
            } else {
                ""
            }

            if (method == "OPTIONS") {
                writeResponse(output, 204, "text/plain", ByteArray(0))
                return
            }

            when (path) {
                "/health" -> writeJson(output, 200, JSONObject().put("ok", true))
                "/info" -> writeJson(output, 200, infoProvider())
                "/config" -> {
                    val reqJson = if (bodyStr.isNotBlank()) JSONObject(bodyStr) else JSONObject()
                    val res = controller.applyConfigJson(reqJson)
                    writeJson(output, 200, res)
                }
                "/capture" -> {
                    try {
                        val frame = controller.captureFreshFrame()
                        val extraHeaders = mapOf(
                            "X-Capture-Timestamp-Ns" to frame.timestampNs.toString(),
                            "X-Frame-Width" to frame.width.toString(),
                            "X-Frame-Height" to frame.height.toString()
                        )
                        writeResponse(output, 200, "image/jpeg", frame.jpeg, extraHeaders)
                    } catch (t: Throwable) {
                        writeJson(output, 503, JSONObject().put("error", t.message ?: "Capture failed"))
                    }
                }
                "/preview" -> streamPreview(output)
                else -> writeJson(output, 404, JSONObject().put("error", "Not found: $path"))
            }
        }
    }

    private suspend fun streamPreview(output: OutputStream) {
        val boundary = "ledcamframe"
        val head = "HTTP/1.1 200 OK\r\n" +
            "Content-Type: multipart/x-mixed-replace; boundary=$boundary\r\n" +
            "Cache-Control: no-cache\r\n" +
            "Connection: close\r\n\r\n"
        output.write(head.toByteArray(Charsets.UTF_8))
        output.flush()

        while (running) {
            val jpg = controller.grabPreviewJpeg()
            if (jpg != null) {
                val partHead = "--$boundary\r\nContent-Type: image/jpeg\r\nContent-Length: ${jpg.size}\r\n\r\n"
                try {
                    output.write(partHead.toByteArray(Charsets.UTF_8))
                    output.write(jpg)
                    output.write("\r\n".toByteArray(Charsets.UTF_8))
                    output.flush()
                } catch (_: Throwable) {
                    break
                }
            }
            delay(125)
        }
    }

    private fun readUntilHeadersEnd(input: BufferedInputStream): ByteArray? {
        val out = ByteArrayOutputStream()
        var matched = 0
        val target = byteArrayOf(13, 10, 13, 10) // \r\n\r\n
        while (out.size() < 65536) {
            val b = input.read()
            if (b == -1) return null
            out.write(b)
            if (b.toByte() == target[matched]) {
                matched++
                if (matched == 4) return out.toByteArray()
            } else {
                matched = if (b.toByte() == target[0]) 1 else 0
            }
        }
        return null
    }

    private fun writeJson(output: OutputStream, status: Int, json: JSONObject) {
        writeResponse(output, status, "application/json", json.toString().toByteArray(Charsets.UTF_8))
    }

    private fun reasonPhrase(status: Int): String = when (status) {
        200 -> "OK"
        204 -> "No Content"
        400 -> "Bad Request"
        403 -> "Forbidden"
        404 -> "Not Found"
        413 -> "Payload Too Large"
        503 -> "Service Unavailable"
        else -> "OK"
    }

    private fun writeResponse(
        output: OutputStream,
        status: Int,
        contentType: String,
        body: ByteArray,
        extraHeaders: Map<String, String> = emptyMap()
    ) {
        val sb = StringBuilder()
        sb.append("HTTP/1.1 ").append(status).append(" ").append(reasonPhrase(status)).append("\r\n")
        sb.append("Content-Type: ").append(contentType).append("\r\n")
        for ((k, v) in extraHeaders) {
            sb.append(k).append(": ").append(v).append("\r\n")
        }
        sb.append("Content-Length: ").append(body.size).append("\r\n")
        sb.append("Connection: close\r\n\r\n")
        output.write(sb.toString().toByteArray(Charsets.UTF_8))
        if (body.isNotEmpty()) {
            output.write(body)
        }
        output.flush()
    }
}
