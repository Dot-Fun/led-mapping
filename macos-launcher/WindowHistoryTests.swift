import Foundation

private func check(_ condition: Bool, _ message: String) {
    if !condition {
        fputs("FAIL: \(message)\n", stderr)
        exit(1)
    }
}

@main
enum WindowHistoryTestRunner {
    static func main() {
        testEmptyHistory()
        testSingleWindowLifecycle()
        testMRUReopenAcrossMultipleWindows()
        testClosingWindowsPreservesLastServerAndFallsBack()
        testUpdateServerURLAndPreferredNewWindowResolution()
        testNormalizeServerURL()
        testIsPrivateLANHost()
        testLANKeyPinVerdict()
        print("ALL_WINDOW_HISTORY_TESTS_PASSED")
    }

    private static func testEmptyHistory() {
        let history = WindowHistory()
        check(history.count == 0, "Empty history should have count 0")
        check(history.reopenTargetID() == nil, "Empty history should have nil reopen target")
        check(history.newWindowServerURL() == nil, "Empty history should have nil newWindowServerURL")
        check(history.lastUsedServerURL == nil, "Empty history should have nil lastUsedServerURL")
    }

    private static func testSingleWindowLifecycle() {
        let history = WindowHistory()
        let win1 = UUID()
        history.register(id: win1, serverURL: "http://127.0.0.1:8780/")

        check(history.count == 1, "Single register should set count == 1")
        check(history.reopenTargetID() == win1, "Single window should be reopen target")
        check(history.serverURL(for: win1) == "http://127.0.0.1:8780", "URL should normalize trailing slash")
        check(history.newWindowServerURL() == "http://127.0.0.1:8780", "⌘N should resolve active window server URL")
    }

    private static func testMRUReopenAcrossMultipleWindows() {
        let history = WindowHistory()
        let win1 = UUID()
        let win2 = UUID()
        let win3 = UUID()

        history.register(id: win1, serverURL: "http://127.0.0.1:8780")
        history.register(id: win2, serverURL: "http://127.0.0.1:8780")
        history.register(id: win3, serverURL: "https://remote-a.ts.net")

        check(history.reopenTargetID() == win3, "Most recently opened window should lead MRU")

        history.markActive(id: win1)
        check(history.reopenTargetID() == win1, "Focusing win1 should promote win1 to reopen head")

        history.markActive(id: win2)
        check(history.reopenTargetID() == win2, "Focusing win2 should promote win2 to reopen head")
    }

    private static func testClosingWindowsPreservesLastServerAndFallsBack() {
        let history = WindowHistory()
        let win1 = UUID()
        let win2 = UUID()

        history.register(id: win1, serverURL: "http://127.0.0.1:8780")
        history.register(id: win2, serverURL: "https://remote-a.ts.net")
        check(history.reopenTargetID() == win2, "win2 starts active")

        history.unregister(id: win2)
        check(history.count == 1, "Closing win2 leaves 1 window")
        check(history.reopenTargetID() == win1, "Dock reopen after closing win2 should focus win1")

        history.unregister(id: win1)
        check(history.count == 0, "Closing win1 leaves 0 windows")
        check(history.reopenTargetID() == nil, "No open windows means nil reopen target")
        check(
            history.lastUsedServerURL == "https://remote-a.ts.net",
            "Closing all windows must preserve lastUsedServerURL for subsequent reopen or ⌘N"
        )
        check(
            history.newWindowServerURL() == "https://remote-a.ts.net",
            "⌘N with 0 open windows should still fall back to lastUsedServerURL"
        )
    }

    private static func testUpdateServerURLAndPreferredNewWindowResolution() {
        let history = WindowHistory()
        let win1 = UUID()
        let win2 = UUID()

        history.register(id: win1, serverURL: "http://127.0.0.1:8780")
        history.register(id: win2, serverURL: "https://remote-b.ts.net")
        history.markActive(id: win2)

        check(
            history.newWindowServerURL(preferredActiveID: win1) == "http://127.0.0.1:8780",
            "Explicit active window ID should override MRU head if provided"
        )

        history.updateServerURL(id: win2, serverURL: "https://remote-c.ts.net/")
        check(history.serverURL(for: win2) == "https://remote-c.ts.net", "updateServerURL should normalize URL")
        check(history.newWindowServerURL() == "https://remote-c.ts.net", "⌘N should inherit switched server URL")
        check(history.lastUsedServerURL == "https://remote-c.ts.net", "Active window update should refresh lastUsedServerURL")
    }

    private static func testNormalizeServerURL() {
        check(WindowHistory.normalizeServerURL("  https://host.ts.net/// \n") == "https://host.ts.net", "Strip whitespace and slashes")
        check(WindowHistory.normalizeServerURL("") == "", "Empty remains empty")
    }

    private static func testIsPrivateLANHost() {
        check(WindowHistory.isPrivateLANHost("192.168.0.48"), "RFC1918 192.168/16 allowed")
        check(WindowHistory.isPrivateLANHost("10.0.1.5"), "RFC1918 10/8 allowed")
        check(WindowHistory.isPrivateLANHost("172.16.0.1"), "RFC1918 172.16/12 lower bound allowed")
        check(WindowHistory.isPrivateLANHost("172.31.255.254"), "RFC1918 172.16/12 upper bound allowed")
        check(WindowHistory.isPrivateLANHost("100.107.167.10"), "Tailscale CGNAT allowed")
        check(WindowHistory.isPrivateLANHost("127.0.0.1"), "Loopback IPv4 allowed")
        check(WindowHistory.isPrivateLANHost("::1"), "Loopback IPv6 allowed")
        check(WindowHistory.isPrivateLANHost("localhost"), "localhost allowed")
        check(WindowHistory.isPrivateLANHost("shuttlebay-1.local."), "mDNS .local allowed")
        check(!WindowHistory.isPrivateLANHost("172.15.0.1"), "172.15 is public")
        check(!WindowHistory.isPrivateLANHost("172.32.0.1"), "172.32 is public")
        check(!WindowHistory.isPrivateLANHost("100.63.0.1"), "100.63 is public")
        check(!WindowHistory.isPrivateLANHost("100.128.0.1"), "100.128 is public")
        check(!WindowHistory.isPrivateLANHost("8.8.8.8"), "Public IPv4 rejected")
        check(!WindowHistory.isPrivateLANHost("example.com"), "Public domain rejected")
        check(!WindowHistory.isPrivateLANHost("sb1.tail03304a.ts.net"), "Tailnet MagicDNS uses real CA cert, not self-signed")
    }

    private static func testLANKeyPinVerdict() {
        check(LANKeyPin.verdict(pinned: nil, presented: "aa") == .firstUse, "No saved key is first use")
        check(LANKeyPin.verdict(pinned: "", presented: "aa") == .firstUse, "Empty saved key is first use")
        check(LANKeyPin.verdict(pinned: "aa", presented: "aa") == .match, "Same key matches")
        check(LANKeyPin.verdict(pinned: "aa", presented: "bb") == .changed, "Different key is a change")
        check(LANKeyPin.slot(host: "Studio.LOCAL", port: 8443) == "studio.local:8443", "Slot is lowercase host and port")
        check(LANKeyPin.slot(host: "studio.local.", port: 8443) == "studio.local:8443", "Trailing dot shares the slot")
        check(LANKeyPin.slot(host: "[::1]", port: 8443) == "::1:8443", "Brackets share the slot")
    }
}
