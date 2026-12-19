package com.dotfun.studio.client

import android.os.Build
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.security.SecureRandom
import java.security.cert.X509Certificate
import javax.net.ssl.HostnameVerifier
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.SSLContext
import javax.net.ssl.SSLSocketFactory
import javax.net.ssl.X509TrustManager
import org.json.JSONObject

object StudioProbe {
    private const val timeoutMs = 3500

    fun getStatus(baseUrl: String): StudioStatus {
        val clean = StudioUrlPolicy.normalize(baseUrl) ?: error("Invalid Studio URL")
        val conn = open("$clean/api/status")
        try {
            conn.requestMethod = "GET"
            conn.connectTimeout = timeoutMs
            conn.readTimeout = timeoutMs
            if (conn.responseCode != 200) error("Studio returned HTTP ${conn.responseCode}")
            val body = BufferedReader(InputStreamReader(conn.inputStream)).use { it.readText() }
            val json = JSONObject(body)
            return StudioStatus(
                bootId = json.optString("server_boot_id"),
                project = json.optString("active_project", json.optString("project")),
                simulation = json.optBoolean("simulation_mode"),
                busy = json.optBoolean("busy")
            )
        } finally {
            conn.disconnect()
        }
    }

    fun open(url: String): HttpURLConnection {
        val parsed = java.net.URI(url)
        val connection = URL(url).openConnection() as HttpURLConnection
        if (connection is HttpsURLConnection && StudioUrlPolicy.isPrivateHost(parsed.host)) {
            connection.sslSocketFactory = privateLanSslFactory()
            connection.hostnameVerifier = HostnameVerifier { host, _ -> host == parsed.host }
        }
        return connection
    }

    fun privateLanSslFactory(): SSLSocketFactory {
        val trustAll = object : X509TrustManager {
            override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) = Unit
            override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) = Unit
            override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
        }
        val context = SSLContext.getInstance("TLS")
        context.init(null, arrayOf(trustAll), SecureRandom())
        return context.socketFactory
    }
}
