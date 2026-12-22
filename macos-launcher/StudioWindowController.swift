import AppKit
import Foundation
import WebKit

/// Weak bridge so WKUserContentController never strongly retains StudioWindowController.
private final class WeakScriptMessageHandler: NSObject, WKScriptMessageHandler {
    weak var target: WKScriptMessageHandler?

    init(target: WKScriptMessageHandler) {
        self.target = target
        super.init()
    }

    func userContentController(
        _ userContentController: WKUserContentController,
        didReceive message: WKScriptMessage
    ) {
        target?.userContentController(userContentController, didReceive: message)
    }
}

/// Native macOS NSWindowController hosting a single WKWebView Studio session.
final class StudioWindowController: NSWindowController,
    NSWindowDelegate,
    WKUIDelegate,
    WKNavigationDelegate,
    WKDownloadDelegate,
    WKScriptMessageHandler
{
    let id = UUID()
    private(set) var serverURL: String
    let webView: WKWebView

    var onDidActivate: ((UUID) -> Void)?
    var onWillClose: ((UUID) -> Void)?
    var onOpenNewWindow: ((String) -> Void)?
    var onRequestRetry: ((UUID) -> Void)?
    var onRequestSwitchServer: ((UUID) -> Void)?

    private var titleObservation: NSKeyValueObservation?
    private var didNotifyClose = false
    private let messageHandlerName = "ledmapBridge"

    init(serverURL: String, isPrimary: Bool, cascadeFrom: NSWindow?) {
        let normalized = WindowHistory.normalizeServerURL(serverURL)
        self.serverURL = normalized

        let config = WKWebViewConfiguration()
        config.websiteDataStore = .default()
        config.mediaTypesRequiringUserActionForPlayback = []
        config.preferences.javaScriptCanOpenWindowsAutomatically = true

        let wv = WKWebView(frame: .zero, configuration: config)
        wv.setValue(false, forKey: "drawsBackground")
        wv.allowsBackForwardNavigationGestures = false
        if #available(macOS 13.3, *) {
            wv.isInspectable = true
        }
        self.webView = wv

        let screen = cascadeFrom?.screen ?? NSScreen.main
        let visible = (screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 920))
        let maxW = max(920, visible.width - 48)
        let maxH = max(620, visible.height - 48)
        let initWidth = min(1440, maxW)
        let initHeight = min(920, maxH)
        let initRect = NSRect(x: 0, y: 0, width: initWidth, height: initHeight)

        let win = NSWindow(
            contentRect: initRect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        win.isReleasedWhenClosed = false
        win.appearance = NSAppearance(named: .darkAqua)
        win.backgroundColor = NSColor(srgbRed: 0.063, green: 0.059, blue: 0.059, alpha: 1.0)
        win.minSize = NSSize(width: 900, height: 600)
        win.contentView = wv

        if isPrimary {
            win.center()
            win.setFrameAutosaveName("LEDMappingStudioMainWindow")
        } else if let ref = cascadeFrom {
            var frame = NSRect(
                x: ref.frame.origin.x + 26,
                y: ref.frame.origin.y - 26,
                width: min(ref.frame.width, visible.width - 32),
                height: min(ref.frame.height, visible.height - 32)
            )
            if frame.maxX > visible.maxX {
                frame.origin.x = visible.minX + 32
            }
            if frame.minY < visible.minY {
                frame.origin.y = visible.maxY - frame.height - 24
            }
            win.setFrame(frame, display: false)
        } else {
            win.center()
        }

        super.init(window: win)
        win.delegate = self
        wv.uiDelegate = self
        wv.navigationDelegate = self

        let proxy = WeakScriptMessageHandler(target: self)
        wv.configuration.userContentController.add(proxy, name: messageHandlerName)

        titleObservation = wv.observe(\.title, options: [.initial, .new]) { [weak self] _, _ in
            self?.refreshWindowTitle()
        }

        load(serverURL: normalized)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    deinit {
        titleObservation?.invalidate()
    }

    var currentURLString: String {
        webView.url?.absoluteString ?? serverURL
    }

    func load(serverURL rawURL: String) {
        let normalized = WindowHistory.normalizeServerURL(rawURL)
        self.serverURL = normalized
        refreshWindowTitle()
        guard let url = URL(string: normalized) else {
            renderErrorPage(title: "Invalid Studio URL", detail: "Could not parse server URL: \(rawURL)")
            return
        }
        webView.load(URLRequest(url: url))
    }

    func reload(fromOrigin: Bool) {
        if webView.url == nil || webView.url?.scheme == "about" {
            load(serverURL: serverURL)
            return
        }
        if fromOrigin {
            webView.reloadFromOrigin()
        } else {
            webView.reload()
        }
    }

    func zoomIn() {
        webView.pageZoom = min(2.5, webView.pageZoom + 0.1)
    }

    func zoomOut() {
        webView.pageZoom = max(0.5, webView.pageZoom - 0.1)
    }

    func resetZoom() {
        webView.pageZoom = 1.0
    }

    private func refreshWindowTitle() {
        guard let win = window else { return }
        let pageTitle = (webView.title ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let baseTitle = pageTitle.isEmpty ? "LED Mapping Studio" : pageTitle
        if let parsed = URL(string: serverURL),
           let host = parsed.host,
           host != "127.0.0.1",
           host != "localhost",
           host != "::1" {
            win.title = "\(baseTitle) — \(host)"
        } else {
            win.title = baseTitle
        }
    }

    // MARK: - NSWindowDelegate

    func windowDidBecomeMain(_ notification: Notification) {
        onDidActivate?(id)
    }

    func windowDidBecomeKey(_ notification: Notification) {
        onDidActivate?(id)
    }

    func windowWillClose(_ notification: Notification) {
        guard !didNotifyClose else { return }
        didNotifyClose = true
        titleObservation?.invalidate()
        titleObservation = nil
        webView.configuration.userContentController.removeScriptMessageHandler(forName: messageHandlerName)
        webView.stopLoading()
        webView.uiDelegate = nil
        webView.navigationDelegate = nil
        onWillClose?(id)
    }

    // MARK: - WKScriptMessageHandler

    func userContentController(
        _ userContentController: WKUserContentController,
        didReceive message: WKScriptMessage
    ) {
        guard let action = message.body as? String else { return }
        switch action {
        case "retry":
            if let onRequestRetry {
                onRequestRetry(id)
            } else {
                load(serverURL: serverURL)
            }
        case "switchServer":
            onRequestSwitchServer?(id)
        default:
            break
        }
    }

    // MARK: - WKUIDelegate

    func webView(
        _ webView: WKWebView,
        runJavaScriptAlertPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping () -> Void
    ) {
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = window?.title ?? "LED Mapping Studio"
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        if let win = window {
            alert.beginSheetModal(for: win) { _ in completionHandler() }
        } else {
            alert.runModal()
            completionHandler()
        }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptConfirmPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (Bool) -> Void
    ) {
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = window?.title ?? "LED Mapping Studio"
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        if let win = window {
            alert.beginSheetModal(for: win) { resp in
                completionHandler(resp == .alertFirstButtonReturn)
            }
        } else {
            completionHandler(alert.runModal() == .alertFirstButtonReturn)
        }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptTextInputPanelWithPrompt prompt: String,
        defaultText: String?,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (String?) -> Void
    ) {
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = window?.title ?? "LED Mapping Studio"
        alert.informativeText = prompt
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 340, height: 24))
        field.stringValue = defaultText ?? ""
        alert.accessoryView = field
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        alert.window.initialFirstResponder = field
        if let win = window {
            alert.beginSheetModal(for: win) { resp in
                completionHandler(resp == .alertFirstButtonReturn ? field.stringValue : nil)
            }
        } else {
            let resp = alert.runModal()
            completionHandler(resp == .alertFirstButtonReturn ? field.stringValue : nil)
        }
    }

    func webView(
        _ webView: WKWebView,
        runOpenPanelWith parameters: WKOpenPanelParameters,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping ([URL]?) -> Void
    ) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.canChooseFiles = true
        if let win = window {
            panel.beginSheetModal(for: win) { resp in
                completionHandler(resp == .OK ? panel.urls : nil)
            }
        } else {
            completionHandler(panel.runModal() == .OK ? panel.urls : nil)
        }
    }

    func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for navigationAction: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        guard let url = navigationAction.request.url else { return nil }
        if isDownloadURL(url) {
            webView.startDownload(using: navigationAction.request) { [weak self] download in
                download.delegate = self
            }
            return nil
        }
        if isSameOrigin(url, as: serverURL) {
            onOpenNewWindow?(url.absoluteString)
        } else {
            NSWorkspace.shared.open(url)
        }
        return nil
    }

    // MARK: - WKNavigationDelegate & WKDownloadDelegate

    func webView(
        _ webView: WKWebView,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        let space = challenge.protectionSpace
        guard space.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              WindowHistory.isPrivateLANHost(space.host),
              let trust = space.serverTrust else {
            completionHandler(.performDefaultHandling, nil)
            return
        }
        let slot = LANKeyPin.slot(host: space.host, port: space.port)
        let reject = { [weak self] in
            completionHandler(.cancelAuthenticationChallenge, nil)
            self?.renderErrorPage(
                title: "Studio Security Key Not Trusted",
                detail: "The server at \(slot) did not present the security key this Mac saved for it."
            )
        }
        guard let hash = LANKeyPin.keyHash(trust) else {
            reject()
            return
        }
        let accept = {
            LANKeyPin.store(hash, slot: slot)
            completionHandler(.useCredential, URLCredential(trust: trust))
        }
        switch LANKeyPin.verdict(pinned: LANKeyPin.pinned(slot: slot), presented: hash) {
        case .firstUse, .match:
            accept()
        case .changed:
            let alert = NSAlert()
            alert.alertStyle = .critical
            alert.messageText = "The Studio server at \(slot) has a new security key"
            alert.informativeText = "This is normal after Studio is reinstalled or its certificate files are deleted. "
                + "It can also mean another device on this network is posing as the Studio server. "
                + "Trust the new key only if you expected the change.\n\nNew key: \(hash.prefix(16))…"
            alert.addButton(withTitle: "Cancel")
            alert.addButton(withTitle: "Trust New Key")
            let decide: (NSApplication.ModalResponse) -> Void = { resp in
                if resp == .alertSecondButtonReturn { accept() } else { reject() }
            }
            if let win = window {
                alert.beginSheetModal(for: win, completionHandler: decide)
            } else {
                decide(alert.runModal())
            }
        }
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        if navigationAction.shouldPerformDownload {
            decisionHandler(.download)
            return
        }
        if let url = navigationAction.request.url,
           let scheme = url.scheme?.lowercased(),
           scheme != "http", scheme != "https", scheme != "about" {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationResponse: WKNavigationResponse,
        decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void
    ) {
        if !navigationResponse.canShowMIMEType {
            decisionHandler(.download)
            return
        }
        decisionHandler(.allow)
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    func download(
        _ download: WKDownload,
        decideDestinationUsing response: URLResponse,
        suggestedFilename: String,
        completionHandler: @escaping (URL?) -> Void
    ) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename
        panel.directoryURL = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
        panel.canCreateDirectories = true
        if let win = window {
            panel.beginSheetModal(for: win) { resp in
                completionHandler(resp == .OK ? panel.url : nil)
            }
        } else {
            completionHandler(panel.runModal() == .OK ? panel.url : nil)
        }
    }

    func webView(
        _ webView: WKWebView,
        didFailProvisionalNavigation navigation: WKNavigation!,
        withError error: Error
    ) {
        handleLoadError(error)
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        handleLoadError(error)
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        webView.reload()
    }

    // MARK: - Helpers

    private func isSameOrigin(_ candidate: URL, as baseString: String) -> Bool {
        guard let base = URL(string: baseString) else { return false }
        let baseScheme = base.scheme?.lowercased()
        let candScheme = candidate.scheme?.lowercased()
        let baseHost = base.host?.lowercased()
        let candHost = candidate.host?.lowercased()
        let basePort = base.port ?? (baseScheme == "https" ? 443 : 80)
        let candPort = candidate.port ?? (candScheme == "https" ? 443 : 80)
        return baseScheme == candScheme && baseHost == candHost && basePort == candPort
    }

    private func isDownloadURL(_ url: URL) -> Bool {
        let path = url.path
        if path.hasSuffix("/export") || path.hasSuffix("/export-modes") || path.hasSuffix("/api/map/export") {
            return true
        }
        if let items = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems,
           items.contains(where: { $0.name == "download" && $0.value == "true" }) {
            return true
        }
        return false
    }

    private func handleLoadError(_ error: Error) {
        let nsErr = error as NSError
        // Ignore benign cancellations and download handoffs (WebKitErrorFrameLoadInterruptedByPolicyChange = 102)
        if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled {
            return
        }
        if nsErr.domain == "WebKitErrorDomain" && nsErr.code == 102 {
            return
        }
        renderErrorPage(
            title: "Unable to Reach Studio Server",
            detail: "\(nsErr.localizedDescription) (\(serverURL))"
        )
    }

    private func escapeHTML(_ text: String) -> String {
        text.replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;")
    }

    private func renderErrorPage(title: String, detail: String) {
        let html = """
        <!doctype html>
        <html lang="en">
        <head>
        <meta charset="utf-8">
        <title>LED Mapping Studio</title>
        <style>
          body {
            margin: 0; height: 100vh; display: flex; align-items: center; justify-content: center;
            background: #100f0f; color: #fffbed; font-family: -apple-system, BlinkMacSystemFont, sans-serif;
          }
          .card {
            max-width: 480px; padding: 28px 32px; border-radius: 14px;
            background: #1a1817; border: 1px solid #302b28; box-shadow: 0 20px 50px rgba(0,0,0,0.45);
          }
          h1 { margin: 0 0 10px; font-size: 18px; font-weight: 600; }
          p { margin: 0 0 20px; font-size: 13px; line-height: 1.5; color: #c4bdb2; word-break: break-word; }
          .row { display: flex; gap: 10px; }
          button {
            appearance: none; border: none; border-radius: 8px; padding: 8px 16px;
            font-size: 13px; font-weight: 600; cursor: pointer;
          }
          .primary { background: #ff3c00; color: #fffbed; }
          .secondary { background: #2c2825; color: #fffbed; }
        </style>
        </head>
        <body>
          <div class="card">
            <h1>\(escapeHTML(title))</h1>
            <p>\(escapeHTML(detail))</p>
            <div class="row">
              <button class="primary" onclick="window.webkit.messageHandlers.\(messageHandlerName).postMessage('retry')">Retry</button>
              <button class="secondary" onclick="window.webkit.messageHandlers.\(messageHandlerName).postMessage('switchServer')">Switch Server...</button>
            </div>
          </div>
        </body>
        </html>
        """
        webView.loadHTMLString(html, baseURL: nil)
    }
}
