package com.ledmapping.cam

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CameraHttpServerSecurityTest {

    @Test
    fun acceptsValidHttpsAndPrivateHttpStudioHosts() {
        val validUrls = listOf(
            "https://studio.tail123.ts.net",
            "https://studio.tail123.ts.net/",
            "https://studio.tail123.ts.net:8443",
            "https://studio.tail123.ts.net:8443/",
            "https://192.168.1.10:8443",
            "https://[::1]:8443",
            "http://192.168.1.10:8780",
            "http://192.168.1.10:8780/",
            "http://100.64.1.2:8780",
            "http://100.127.255.254:8780",
            "http://10.0.0.5:8780",
            "http://172.16.0.1:8780",
            "http://172.31.255.254:8780",
            "http://127.0.0.1:8780",
            "http://[::1]:8780",
            "http://localhost:8780",
            "http://studio.local:8780"
        )

        for (url in validUrls) {
            assertTrue("Expected valid Studio host URL: $url", CameraHttpServer.isValidStudioHostUrl(url))
        }
    }

    @Test
    fun normalizesTrailingSlashFromValidStudioHostUrls() {
        assertEquals(
            "https://studio.tail123.ts.net",
            CameraHttpServer.normalizeStudioHostUrl("https://studio.tail123.ts.net/")
        )
        assertEquals(
            "http://192.168.1.10:8780",
            CameraHttpServer.normalizeStudioHostUrl("http://192.168.1.10:8780/")
        )
        assertEquals(
            "http://100.64.1.2:8780",
            CameraHttpServer.normalizeStudioHostUrl("http://100.64.1.2:8780")
        )
    }

    @Test
    fun rejectsPublicHttpMalformedOrInjectedStudioHosts() {
        val invalidUrls = listOf(
            "",
            "   ",
            "http://attacker.example",
            "http://attacker.example:8780",
            "http://8.8.8.8:8780",
            "http://studio.tail123.ts.net",
            "http://172.15.255.255:8780",
            "http://172.32.0.1:8780",
            "http://100.63.255.255:8780",
            "http://100.128.0.1:8780",
            "http://169.254.169.254:8780",
            "http://[fe80::1]:8780",
            "http://.local:8780",
            "http://0177.0.0.1:8780",
            "http://2130706433:8780",
            "https://user:pass@host",
            "https://user@studio.tail123.ts.net",
            "https://@studio.tail123.ts.net",
            "https://host/evil",
            "https://host//",
            "https://host?query=1",
            "https://host#frag",
            "https://host\r\nX-Injected: 1",
            "http://192.168.1.10:8780\n",
            "http://192.168.1.10:8780 ",
            "ftp://192.168.1.10:8780",
            "javascript:alert(1)",
            "http://192.168.1.10:0",
            "http://192.168.1.10:70000",
            "http://192.168.1.10:",
            "https://" + "a".repeat(250) + ".example"
        )

        for (url in invalidUrls) {
            assertFalse("Expected invalid Studio host URL to be rejected: $url", CameraHttpServer.isValidStudioHostUrl(url))
            assertNull("Expected normalizeStudioHostUrl to return null: $url", CameraHttpServer.normalizeStudioHostUrl(url))
        }
    }

    @Test
    fun rejectsAnyNonEmptyOriginAndAllowsMissingOrBlankOrigin() {
        assertFalse(CameraHttpServer.shouldRejectOrigin(null))
        assertFalse(CameraHttpServer.shouldRejectOrigin(""))
        assertFalse(CameraHttpServer.shouldRejectOrigin("   "))

        assertTrue(CameraHttpServer.shouldRejectOrigin("https://evil.example"))
        assertTrue(CameraHttpServer.shouldRejectOrigin("http://localhost:5173"))
        assertTrue(CameraHttpServer.shouldRejectOrigin("https://studio.tail123.ts.net"))
        assertTrue(CameraHttpServer.shouldRejectOrigin("null"))
    }
}
