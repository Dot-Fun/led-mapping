package com.dotfun.studio.client

import java.net.InetAddress
import java.net.URI
import java.util.Locale

data class StudioServer(
    val label: String,
    val url: String,
    val project: String = "",
    val bootId: String = "",
    val via: String = "Wi-Fi",
    val isLocal: Boolean = false,
    val online: Boolean = false
)

data class StudioStatus(
    val bootId: String,
    val project: String,
    val simulation: Boolean,
    val busy: Boolean
)

object StudioUrlPolicy {
    fun normalize(raw: String): String? {
        val value = raw.trim().trimEnd('/')
        if (value.length > 256 || value.any { it.isISOControl() || it.isWhitespace() }) return null
        val uri = runCatching { URI(value) }.getOrNull() ?: return null
        val scheme = uri.scheme?.lowercase() ?: return null
        if (scheme != "http" && scheme != "https") return null
        if (uri.userInfo != null || uri.query != null || uri.fragment != null || uri.host.isNullOrBlank()) return null
        if (uri.path != null && uri.path != "" && uri.path != "/") return null
        val port = runCatching { uri.port }.getOrDefault(-1)
        if (port !in -1..65535 || port == 0) return null
        val host = uri.host ?: return null
        if (scheme == "http" && !isPrivateHost(host)) return null
        val renderedHost = if (host.contains(':')) "[$host]" else host
        val defaultPort = (scheme == "http" && port == 80) || (scheme == "https" && port == 443)
        return "$scheme://$renderedHost" + if (port > 0 && !defaultPort) ":$port" else ""
    }

    fun isPrivateHost(raw: String): Boolean {
        val host = raw.trim().trimEnd('.').lowercase()
        if (host == "localhost" || host.endsWith(".local")) return true
        // Never resolve arbitrary hostnames here. A public hostname can resolve to a
        // private address (or change its answer) and accidentally cross the cleartext
        // or trust-all TLS boundary. Only literal IP addresses are eligible below.
        val literal = host.removePrefix("[").removeSuffix("]")
        val isIpv4Literal = literal.matches(Regex("\\d{1,3}(\\.\\d{1,3}){3}"))
        val isIpv6Literal = literal.contains(':')
        if (!isIpv4Literal && !isIpv6Literal) return false
        val address = runCatching { InetAddress.getByName(literal) }.getOrNull() ?: return false
        val bytes = address.address
        if (bytes.size != 4) {
            if (address.isLoopbackAddress) return true
            // IPv6 unique-local (fc00::/7) and link-local (fe80::/10) addresses
            // are the local-network equivalents of RFC1918 IPv4 addresses.
            val first = bytes.firstOrNull()?.toInt()?.and(0xff) ?: return false
            val second = bytes.getOrNull(1)?.toInt()?.and(0xff) ?: return false
            return first == 0xfc || first == 0xfd || (first == 0xfe && second and 0xc0 == 0x80)
        }
        val a = bytes[0].toInt() and 255
        val b = bytes[1].toInt() and 255
        return a == 10 || a == 127 || (a == 172 && b in 16..31) || (a == 192 && b == 168) || (a == 100 && b in 64..127)
    }
}

object StudioTxtRecord {
    fun parse(attributes: Map<String, ByteArray>): Map<String, String> = attributes.mapNotNull { (key, value) ->
        val text = value.toString(Charsets.UTF_8).trim()
        if (text.isEmpty()) null else key.lowercase(Locale.ROOT) to text
    }.toMap()
}
