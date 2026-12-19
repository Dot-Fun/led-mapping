package com.dotfun.studio.client

import android.content.Context
import android.net.wifi.WifiManager
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import java.util.Locale

/**
 * Discovers the Studio host's existing Bonjour advertisement.
 *
 * Studio already publishes `_ledmap._tcp.local.` with an HTTPS/Tailnet `url`
 * when configured, a trusted-LAN `lan_url` fallback, and a boot id. The client
 * does not start a server or perform any mapping work. It only turns those
 * records into candidates for the native picker and then opens the existing
 * touch UI in a WebView.
 */
class StudioDiscovery(
    context: Context,
    private val onChanged: (List<StudioServer>) -> Unit
) {
    companion object {
        private const val SERVICE_TYPE = "_ledmap._tcp."
    }

    private val appContext = context.applicationContext
    private val nsd = appContext.getSystemService(Context.NSD_SERVICE) as NsdManager
    private val wifi = appContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
    private val lock = Any()
    private val candidates = linkedMapOf<String, StudioServer>()
    private val serviceUrls = mutableMapOf<String, Set<String>>()
    private val resolving = mutableSetOf<String>()
    private var discoveryListener: NsdManager.DiscoveryListener? = null
    private var multicastLock: WifiManager.MulticastLock? = null
    private var running = false

    fun start() {
        synchronized(lock) {
            if (running) return
            running = true
            candidates.clear()
            serviceUrls.clear()
            resolving.clear()
            acquireMulticastLock()

            val listener = object : NsdManager.DiscoveryListener {
                override fun onDiscoveryStarted(serviceType: String) = Unit

                override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                    val key = serviceKey(serviceInfo)
                    synchronized(lock) {
                        if (!running || !resolving.add(key)) return
                    }
                    runCatching {
                        nsd.resolveService(serviceInfo, resolveListener(key))
                    }.onFailure {
                        synchronized(lock) { resolving.remove(key) }
                    }
                }

                override fun onServiceLost(serviceInfo: NsdServiceInfo) {
                    removeService(serviceKey(serviceInfo))
                }

                override fun onDiscoveryStopped(serviceType: String) = Unit

                override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {
                    synchronized(lock) {
                        running = false
                        discoveryListener = null
                        resolving.clear()
                    }
                    releaseMulticastLock()
                }

                override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {
                    // NsdManager has already stopped delivering results in this case.
                    synchronized(lock) {
                        discoveryListener = null
                        running = false
                        resolving.clear()
                    }
                    releaseMulticastLock()
                }
            }
            discoveryListener = listener
            runCatching {
                nsd.discoverServices(SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, listener)
            }.onFailure {
                discoveryListener = null
                running = false
                releaseMulticastLock()
            }
        }
        publish()
    }

    fun refresh() {
        stop()
        start()
    }

    fun stop() {
        val listener: NsdManager.DiscoveryListener?
        synchronized(lock) {
            if (!running && discoveryListener == null) {
                releaseMulticastLock()
                return
            }
            running = false
            listener = discoveryListener
            discoveryListener = null
            resolving.clear()
            serviceUrls.clear()
            candidates.clear()
        }
        if (listener != null) {
            runCatching { nsd.stopServiceDiscovery(listener) }
        }
        releaseMulticastLock()
        publish()
    }

    private fun resolveListener(key: String): NsdManager.ResolveListener = object : NsdManager.ResolveListener {
        override fun onServiceResolved(serviceInfo: NsdServiceInfo) {
            synchronized(lock) { resolving.remove(key) }
            val txt = StudioTxtRecord.parse(serviceInfo.attributes)
            val host = serviceInfo.host?.hostName
                ?.trim()
                ?.trimEnd('.')
                .orEmpty()
            val label = txt["host"]?.takeIf { it.isNotBlank() }
                ?: host.ifBlank { serviceInfo.serviceName }
            val rawCandidates = buildList {
                txt["url"]?.let(::add)
                txt["lan_url"]?.let(::add)
                if (isEmpty() && host.isNotBlank() && serviceInfo.port > 0) {
                    val scheme = if (serviceInfo.port == 443) "https" else "http"
                    add(if (serviceInfo.port == 443) "$scheme://$host" else "$scheme://$host:${serviceInfo.port}")
                }
            }
            val normalized = rawCandidates.mapNotNull(StudioUrlPolicy::normalize).distinct()
            if (normalized.isEmpty()) return
            val local = normalized.any { isLocalUrl(it) }
            val newServers = normalized.map { url ->
                StudioServer(
                    label = label,
                    url = url,
                    project = txt["project"].orEmpty(),
                    bootId = txt["boot_id"].orEmpty(),
                    via = "Wi-Fi",
                    isLocal = local
                )
            }
            synchronized(lock) {
                if (!running) return
                serviceUrls[key] = normalized.toSet()
                newServers.forEach { server ->
                    candidates[server.url] = merge(candidates[server.url], server)
                }
            }
            publish()
        }

        override fun onResolveFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {
            synchronized(lock) { resolving.remove(key) }
        }
    }

    private fun removeService(key: String) {
        val removed: Set<String>
        synchronized(lock) {
            resolving.remove(key)
            removed = serviceUrls.remove(key).orEmpty()
            removed.forEach { url ->
                if (serviceUrls.values.none { url in it }) candidates.remove(url)
            }
        }
        if (removed.isNotEmpty()) publish()
    }

    private fun merge(old: StudioServer?, fresh: StudioServer): StudioServer {
        if (old == null) return fresh
        return fresh.copy(
            label = fresh.label.ifBlank { old.label },
            project = fresh.project.ifBlank { old.project },
            bootId = fresh.bootId.ifBlank { old.bootId },
            online = old.online
        )
    }

    private fun serviceKey(serviceInfo: NsdServiceInfo): String =
        "${serviceInfo.serviceName.lowercase(Locale.ROOT)}|${serviceInfo.serviceType.lowercase(Locale.ROOT)}"

    private fun isLocalUrl(url: String): Boolean {
        val host = runCatching { java.net.URI(url).host }.getOrNull().orEmpty()
        return host.equals("localhost", ignoreCase = true) ||
            host.endsWith(".local", ignoreCase = true) ||
            StudioUrlPolicy.isPrivateHost(host)
    }

    private fun publish() {
        val snapshot = synchronized(lock) { candidates.values.toList() }
        onChanged(snapshot)
    }

    private fun acquireMulticastLock() {
        val manager = wifi ?: return
        runCatching {
            multicastLock = manager.createMulticastLock("DotFunStudioDiscovery").apply {
                setReferenceCounted(false)
                acquire()
            }
        }.onFailure { multicastLock = null }
    }

    private fun releaseMulticastLock() {
        val lock = multicastLock ?: return
        multicastLock = null
        runCatching { if (lock.isHeld) lock.release() }
    }
}
