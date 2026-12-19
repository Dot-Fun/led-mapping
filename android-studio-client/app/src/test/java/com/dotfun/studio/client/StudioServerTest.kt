package com.dotfun.studio.client

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StudioServerTest {
    @Test
    fun normalizesTrustedHttpAndDefaultPorts() {
        assertEquals("http://192.168.1.25:8780", StudioUrlPolicy.normalize(" HTTP://192.168.1.25:8780/ "))
        assertEquals("http://localhost", StudioUrlPolicy.normalize("http://localhost:80/"))
        assertEquals("https://studio.example", StudioUrlPolicy.normalize("HTTPS://studio.example:443/"))
    }

    @Test
    fun allowsTailnetHttpsAndRejectsPublicHttp() {
        assertEquals("https://studio.tailnet.ts.net", StudioUrlPolicy.normalize("https://studio.tailnet.ts.net/"))
        assertEquals(null, StudioUrlPolicy.normalize("http://studio.example.com:8780"))
        assertEquals(null, StudioUrlPolicy.normalize("http://8.8.8.8:8780"))
    }

    @Test
    fun rejectsUrlComponentsThatCouldChangeTheTarget() {
        assertEquals(null, StudioUrlPolicy.normalize("http://192.168.1.25:8780/path"))
        assertEquals(null, StudioUrlPolicy.normalize("http://192.168.1.25:8780/?touch=1"))
        assertEquals(null, StudioUrlPolicy.normalize("http://user:pass@192.168.1.25:8780"))
        assertEquals(null, StudioUrlPolicy.normalize("http://192.168.1.25:8780/#fragment"))
        assertEquals(null, StudioUrlPolicy.normalize("http://192.168.1.25:0"))
    }

    @Test
    fun privateHostBoundariesStayPrivate() {
        assertTrue(StudioUrlPolicy.isPrivateHost("10.0.0.1"))
        assertTrue(StudioUrlPolicy.isPrivateHost("172.16.20.5"))
        assertTrue(StudioUrlPolicy.isPrivateHost("192.168.1.10"))
        assertTrue(StudioUrlPolicy.isPrivateHost("100.100.1.4"))
        assertTrue(StudioUrlPolicy.isPrivateHost("localhost"))
        assertTrue(StudioUrlPolicy.isPrivateHost("studio.local"))
        assertTrue(StudioUrlPolicy.isPrivateHost("[fd12::1]"))
        assertFalse(StudioUrlPolicy.isPrivateHost("172.15.20.5"))
        assertFalse(StudioUrlPolicy.isPrivateHost("8.8.8.8"))
        assertFalse(StudioUrlPolicy.isPrivateHost("studio.example.com"))
    }

    @Test
    fun parsesBonjourTxtCaseInsensitively() {
        val parsed = StudioTxtRecord.parse(
            mapOf(
                "URL" to "https://studio.example".toByteArray(),
                "PROJECT" to "Meridian Hall".toByteArray(),
                "empty" to byteArrayOf()
            )
        )
        assertEquals("https://studio.example", parsed["url"])
        assertEquals("Meridian Hall", parsed["project"])
        assertFalse(parsed.containsKey("empty"))
    }
}
