import AppKit
import Foundation

@main
enum LEDMappingStudioApp {
    static let defaultBundleID = "co.dotfun.led-mapping-studio"

    static func main() {
        let bundleID = Bundle.main.bundleIdentifier ?? defaultBundleID
        let myPID = ProcessInfo.processInfo.processIdentifier
        let reopenName = Notification.Name("\(bundleID).reopen")

        // Single-instance process guard: if another instance is already running, raise its MRU window and exit.
        let others = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
            .filter { $0.processIdentifier != myPID && !$0.isTerminated }
        if let existing = others.first {
            DistributedNotificationCenter.default().postNotificationName(
                reopenName,
                object: nil,
                userInfo: nil,
                deliverImmediately: true
            )
            if #available(macOS 14.0, *) {
                existing.activate()
            } else {
                existing.activate(options: [.activateAllWindows, .activateIgnoringOtherApps])
            }
            return
        }

        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let delegate = LauncherAppDelegate(bundleID: bundleID)
        app.delegate = delegate
        app.run()
    }
}

final class LauncherAppDelegate: NSObject, NSApplicationDelegate {
    private struct DiscoveredServer {
        let label: String
        let url: String
        let isLocal: Bool
        let bootId: String
        let via: String
    }

    private enum ServerChoiceMode {
        case openOrFocus
        case newWindow
        case switchActiveWindow(UUID?)
    }

    private final class BonjourStudioFinder: NSObject, NetServiceBrowserDelegate, NetServiceDelegate {
        private let browser = NetServiceBrowser()
        private var services: [NetService] = []
        private var found: [(label: String, url: String, via: String)] = []

        func search(timeoutSec: Double = 1.1) -> [(label: String, url: String, via: String)] {
            browser.delegate = self
            browser.searchForServices(ofType: "_ledmap._tcp.", inDomain: "local.")
            let deadline = Date().addingTimeInterval(timeoutSec)
            while Date() < deadline {
                RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.05))
            }
            browser.stop()
            for svc in services {
                svc.stop()
            }
            return found
        }

        func netServiceBrowser(_ browser: NetServiceBrowser, didFind service: NetService, moreComing: Bool) {
            services.append(service)
            service.delegate = self
            service.resolve(withTimeout: 0.9)
        }

        func netServiceDidResolveAddress(_ sender: NetService) {
            var txt: [String: String] = [:]
            if let data = sender.txtRecordData() {
                let rawDict = NetService.dictionary(fromTXTRecord: data)
                for (k, v) in rawDict {
                    if let s = String(data: v, encoding: .utf8), !s.isEmpty {
                        txt[k] = s
                    }
                }
            }
            let hostLabel = txt["host"] ?? sender.hostName?.trimmingCharacters(in: CharacterSet(charactersIn: ".")) ?? sender.name
            if let primary = txt["url"], !primary.isEmpty {
                let clean = primary.hasSuffix("/") ? String(primary.dropLast()) : primary
                found.append((hostLabel, clean, "Wi-Fi"))
            }
            if let lan = txt["lan_url"], !lan.isEmpty, lan != txt["url"] {
                let clean = lan.hasSuffix("/") ? String(lan.dropLast()) : lan
                found.append((hostLabel, clean, "Wi-Fi"))
            }
            if txt["url"] == nil, txt["lan_url"] == nil,
               let host = sender.hostName?.trimmingCharacters(in: CharacterSet(charactersIn: ".")),
               sender.port > 0 {
                let scheme = sender.port == 443 ? "https" : "http"
                let url = sender.port == 443 ? "\(scheme)://\(host)" : "\(scheme)://\(host):\(sender.port)"
                found.append((hostLabel, url, "Wi-Fi"))
            }
        }
    }

    private final class PrivateLANTLSDelegate: NSObject, URLSessionDelegate {
        func urlSession(
            _ session: URLSession,
            didReceive challenge: URLAuthenticationChallenge,
            completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
        ) {
            let space = challenge.protectionSpace
            if space.authenticationMethod == NSURLAuthenticationMethodServerTrust,
               WindowHistory.isPrivateLANHost(space.host),
               let trust = space.serverTrust {
                // Probes never store a pin: only a window load does, where the user can see a key change.
                let slot = LANKeyPin.slot(host: space.host, port: space.port)
                if let hash = LANKeyPin.keyHash(trust),
                   LANKeyPin.verdict(pinned: LANKeyPin.pinned(slot: slot), presented: hash) != .changed {
                    completionHandler(.useCredential, URLCredential(trust: trust))
                } else {
                    completionHandler(.cancelAuthenticationChallenge, nil)
                }
                return
            }
            completionHandler(.performDefaultHandling, nil)
        }
    }

    private lazy var probeSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.waitsForConnectivity = false
        return URLSession(configuration: cfg, delegate: PrivateLANTLSDelegate(), delegateQueue: nil)
    }()

    private let bundleID: String
    private let repoRoot: String
    private let port: Int
    private let openMode: String
    private let pinnedRemoteURL: String
    private let clientURL: String
    private var activeURLOverride: String?
    private let agentLabel: String
    private let plistPath: String
    private let logPath: String
    private var managedProcess: Process?
    private var launchInFlight = false

    private let windowHistory = WindowHistory()
    private var windowControllers: [UUID: StudioWindowController] = [:]

    private let prefServerKey = "LEDMapPreferredServer"
    private let recentServersKey = "LEDMapRecentServers"

    init(bundleID: String) {
        self.bundleID = bundleID
        let info = Bundle.main.infoDictionary ?? [:]
        let env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        self.repoRoot = env["LEDMAP_REPO_ROOT"] ?? (info["LEDMapRepoRoot"] as? String) ?? ""
        self.port = Int(env["LEDMAP_PORT"] ?? "") ?? (info["LEDMapPort"] as? Int) ?? 8780
        self.openMode = (env["LEDMAP_OPEN_MODE"] ?? (info["LEDMapOpenMode"] as? String) ?? "native").lowercased()
        let rawRemote = (env["LEDMAP_REMOTE_URL"] ?? (info["LEDMapRemoteURL"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        self.clientURL = WindowHistory.normalizeServerURL(info["LEDMapClientURL"] as? String ?? "")
        self.pinnedRemoteURL = rawRemote.hasSuffix("/") ? String(rawRemote.dropLast()) : rawRemote
        self.agentLabel = (info["LEDMapLaunchAgentLabel"] as? String) ?? "co.dotfun.led-mapping-studio"
        self.plistPath = "\(home)/Library/LaunchAgents/\(self.agentLabel).plist"
        self.logPath = "\(home)/Library/Logs/led-mapping-studio.log"
        super.init()
    }

    private var isNativeWindowMode: Bool {
        openMode == "native" || openMode == "app"
    }

    private var localURLString: String {
        "http://127.0.0.1:\(port)"
    }

    private var currentRemoteURL: String? {
        if !pinnedRemoteURL.isEmpty { return pinnedRemoteURL }
        if let ov = activeURLOverride, ov != localURLString { return ov }
        if let saved = UserDefaults.standard.string(forKey: prefServerKey), !saved.isEmpty, saved != "local" {
            return saved
        }
        return clientURL.isEmpty ? nil : clientURL
    }

    private var isRemoteClient: Bool {
        currentRemoteURL != nil
    }

    private var studioURLString: String {
        currentRemoteURL ?? localURLString
    }

    private var statusURL: URL {
        URL(string: "\(localURLString)/api/status")!
    }

    private var guiDomain: String {
        "gui/\(getuid())"
    }

    private func activateApp() {
        if #available(macOS 14.0, *) {
            NSApp.activate()
        } else {
            NSApp.activate(ignoringOtherApps: true)
        }
    }

    private func buildEnvironment() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let extra = [
            "\(home)/.local/bin",
            "\(home)/.homebrew/bin",
            "\(home)/.homebrew/sbin",
            "/opt/homebrew/bin",
            "/opt/homebrew/sbin",
            "/usr/local/bin",
            "/Applications/Tailscale.app/Contents/MacOS",
            "/usr/bin",
            "/bin",
            "/usr/sbin",
            "/sbin",
        ].joined(separator: ":")
        let existing = env["PATH"] ?? ""
        env["PATH"] = existing.isEmpty ? extra : "\(extra):\(existing)"
        env.removeValue(forKey: "LEDMAP_PUBLIC_ORIGIN")
        return env
    }

    // MARK: - Application Lifecycle

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMainMenu()
        DistributedNotificationCenter.default().addObserver(
            self,
            selector: #selector(handleDistributedReopen),
            name: Notification.Name("\(bundleID).reopen"),
            object: nil
        )
        ensureServerAndOpenWebApp(mode: .openOrFocus)
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        handleReopenRequest()
        return false
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    func applicationWillTerminate(_ notification: Notification) {
        DistributedNotificationCenter.default().removeObserver(self)
        // Only terminate a direct child server spawned without launchd; leave Start-on-Boot launchd running on ⌘Q.
        if let proc = managedProcess, proc.isRunning {
            proc.terminate()
            proc.waitUntilExit()
        }
        managedProcess = nil
    }

    @objc private func handleDistributedReopen(_ notification: Notification) {
        DispatchQueue.main.async { [weak self] in
            self?.handleReopenRequest()
        }
    }

    private func handleReopenRequest() {
        if isNativeWindowMode {
            if focusMostRecentWindowIfAny() {
                return
            }
            if !pinnedRemoteURL.isEmpty {
                openNativeWindow(targetURL: pinnedRemoteURL, isNewWindow: false)
                return
            }
            if let lastURL = windowHistory.lastUsedServerURL, !lastURL.isEmpty {
                if launchInFlight { return }
                launchInFlight = true
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    guard let self else { return }
                    let healthy = self.probeStudioEndpoint(baseURL: lastURL, timeoutSec: 1.5) != nil
                    DispatchQueue.main.async {
                        self.launchInFlight = false
                        if healthy {
                            self.activeURLOverride = lastURL
                            self.openNativeWindow(targetURL: lastURL, isNewWindow: false)
                        } else {
                            self.ensureServerAndOpenWebApp(mode: .openOrFocus)
                        }
                    }
                }
                return
            }
            ensureServerAndOpenWebApp(mode: .openOrFocus)
            return
        }

        ensureServerAndOpenWebApp(mode: .openOrFocus)
    }

    // MARK: - Main Menu Bar

    private func setupMainMenu() {
        let mainMenu = NSMenu()
        let appName = (Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String)
            ?? (Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as? String)
            ?? "LED Mapping Studio"

        // Application menu
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu()
        appMenuItem.submenu = appMenu

        appMenu.addItem(withTitle: "About \(appName)", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(NSMenuItem.separator())

        if pinnedRemoteURL.isEmpty {
            let prefItem = NSMenuItem(title: "Switch Server...", action: #selector(menuChooseServer), keyEquivalent: ",")
            prefItem.target = self
            appMenu.addItem(prefItem)
            appMenu.addItem(NSMenuItem.separator())
        }

        appMenu.addItem(withTitle: "Hide \(appName)", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let hideOthersItem = NSMenuItem(title: "Hide Others", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h")
        hideOthersItem.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(hideOthersItem)
        appMenu.addItem(withTitle: "Show All", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        appMenu.addItem(NSMenuItem.separator())

        appMenu.addItem(withTitle: "Quit \(appName)", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        if pinnedRemoteURL.isEmpty && clientURL.isEmpty {
            let stopQuitItem = NSMenuItem(title: "Stop Server & Quit", action: #selector(menuStopServerAndQuit), keyEquivalent: "q")
            stopQuitItem.keyEquivalentModifierMask = [.command, .option]
            stopQuitItem.target = self
            appMenu.addItem(stopQuitItem)
        }

        // File menu
        let fileMenuItem = NSMenuItem()
        mainMenu.addItem(fileMenuItem)
        let fileMenu = NSMenu(title: "File")
        fileMenuItem.submenu = fileMenu

        let newWinItem = NSMenuItem(title: "New Window", action: #selector(menuNewWindow), keyEquivalent: "n")
        newWinItem.target = self
        fileMenu.addItem(newWinItem)

        if pinnedRemoteURL.isEmpty {
            let newWinServerItem = NSMenuItem(title: "New Window on Server...", action: #selector(menuNewWindowOnServer), keyEquivalent: "N")
            newWinServerItem.keyEquivalentModifierMask = [.command, .shift]
            newWinServerItem.target = self
            fileMenu.addItem(newWinServerItem)

            let switchItem = NSMenuItem(title: "Switch Server...", action: #selector(menuChooseServer), keyEquivalent: "")
            switchItem.target = self
            fileMenu.addItem(switchItem)
        }

        let openBrowserItem = NSMenuItem(title: "Open in Default Browser", action: #selector(menuOpenActiveInBrowser), keyEquivalent: "b")
        openBrowserItem.keyEquivalentModifierMask = [.command, .option]
        openBrowserItem.target = self
        fileMenu.addItem(openBrowserItem)

        fileMenu.addItem(NSMenuItem.separator())
        fileMenu.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")

        // Edit menu (First Responder selectors keep copy/paste/undo working in inputs & Shader Editor)
        let editMenuItem = NSMenuItem()
        mainMenu.addItem(editMenuItem)
        let editMenu = NSMenu(title: "Edit")
        editMenuItem.submenu = editMenu

        editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        let redoItem = NSMenuItem(title: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        redoItem.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(redoItem)
        editMenu.addItem(NSMenuItem.separator())
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")

        // View menu
        let viewMenuItem = NSMenuItem()
        mainMenu.addItem(viewMenuItem)
        let viewMenu = NSMenu(title: "View")
        viewMenuItem.submenu = viewMenu

        let reloadItem = NSMenuItem(title: "Reload", action: #selector(menuReload), keyEquivalent: "r")
        reloadItem.target = self
        viewMenu.addItem(reloadItem)

        let forceReloadItem = NSMenuItem(title: "Force Reload", action: #selector(menuForceReload), keyEquivalent: "R")
        forceReloadItem.keyEquivalentModifierMask = [.command, .shift]
        forceReloadItem.target = self
        viewMenu.addItem(forceReloadItem)

        viewMenu.addItem(NSMenuItem.separator())

        let resetZoomItem = NSMenuItem(title: "Actual Size", action: #selector(menuResetZoom), keyEquivalent: "0")
        resetZoomItem.target = self
        viewMenu.addItem(resetZoomItem)

        let zoomInItem = NSMenuItem(title: "Zoom In", action: #selector(menuZoomIn), keyEquivalent: "+")
        zoomInItem.target = self
        viewMenu.addItem(zoomInItem)

        let zoomOutItem = NSMenuItem(title: "Zoom Out", action: #selector(menuZoomOut), keyEquivalent: "-")
        zoomOutItem.target = self
        viewMenu.addItem(zoomOutItem)

        viewMenu.addItem(NSMenuItem.separator())
        let fullScreenItem = NSMenuItem(title: "Toggle Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        fullScreenItem.keyEquivalentModifierMask = [.command, .control]
        viewMenu.addItem(fullScreenItem)

        // Window menu
        let windowMenuItem = NSMenuItem()
        mainMenu.addItem(windowMenuItem)
        let windowMenu = NSMenu(title: "Window")
        windowMenuItem.submenu = windowMenu

        windowMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windowMenu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        windowMenu.addItem(NSMenuItem.separator())
        windowMenu.addItem(withTitle: "Bring All to Front", action: #selector(NSApplication.arrangeInFront(_:)), keyEquivalent: "")

        NSApp.mainMenu = mainMenu
        NSApp.windowsMenu = windowMenu
    }

    // MARK: - Dock Menu

    func applicationDockMenu(_ sender: NSApplication) -> NSMenu? {
        let menu = NSMenu()

        if isNativeWindowMode {
            let showItem = NSMenuItem(title: "Show Studio Window", action: #selector(menuShowStudioWindow), keyEquivalent: "")
            showItem.target = self
            menu.addItem(showItem)

            let newItem = NSMenuItem(title: "New Window", action: #selector(menuNewWindow), keyEquivalent: "")
            newItem.target = self
            menu.addItem(newItem)

            let browserItem = NSMenuItem(title: "Open in Default Browser", action: #selector(menuOpenActiveInBrowser), keyEquivalent: "")
            browserItem.target = self
            menu.addItem(browserItem)

            if pinnedRemoteURL.isEmpty {
                let switchItem = NSMenuItem(title: "Switch Server...", action: #selector(menuChooseServer), keyEquivalent: "")
                switchItem.target = self
                menu.addItem(switchItem)
            }

            if !isRemoteClient && pinnedRemoteURL.isEmpty {
                menu.addItem(NSMenuItem.separator())
                addLocalServerMenuItems(to: menu)
            } else {
                menu.addItem(NSMenuItem.separator())
                let quitItem = NSMenuItem(title: "Quit", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "")
                menu.addItem(quitItem)
            }
            return menu
        }

        if let remote = currentRemoteURL {
            let hostLabel = URL(string: remote)?.host ?? remote
            let openItem = NSMenuItem(title: "Open Remote Studio (\(hostLabel))", action: #selector(menuShowStudioWindow), keyEquivalent: "")
            openItem.target = self
            menu.addItem(openItem)

            let browserItem = NSMenuItem(title: "Open in Default Browser", action: #selector(menuOpenActiveInBrowser), keyEquivalent: "")
            browserItem.target = self
            menu.addItem(browserItem)

            if pinnedRemoteURL.isEmpty {
                let switchItem = NSMenuItem(title: "Switch Server...", action: #selector(menuChooseServer), keyEquivalent: "")
                switchItem.target = self
                menu.addItem(switchItem)
            }

            menu.addItem(NSMenuItem.separator())
            let quitItem = NSMenuItem(title: "Quit", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "")
            menu.addItem(quitItem)
            return menu
        }

        let openItem = NSMenuItem(title: "Open Studio Web App", action: #selector(menuShowStudioWindow), keyEquivalent: "")
        openItem.target = self
        menu.addItem(openItem)

        let switchItem = NSMenuItem(title: "Switch Server...", action: #selector(menuChooseServer), keyEquivalent: "")
        switchItem.target = self
        menu.addItem(switchItem)

        menu.addItem(NSMenuItem.separator())
        addLocalServerMenuItems(to: menu)
        return menu
    }

    private func addLocalServerMenuItems(to menu: NSMenu) {
        if let tailnetURL = resolveTailnetURL() {
            let tsItem = NSMenuItem(title: "Open Tailnet URL (\(tailnetURL.host ?? "Tailnet"))", action: #selector(menuOpenTailnet), keyEquivalent: "")
            tsItem.target = self
            menu.addItem(tsItem)
        }

        let restartItem = NSMenuItem(title: "Restart Server", action: #selector(menuRestartServer), keyEquivalent: "")
        restartItem.target = self
        menu.addItem(restartItem)

        let bootItem = NSMenuItem(title: "Start on Boot", action: #selector(menuToggleStartOnBoot), keyEquivalent: "")
        bootItem.target = self
        bootItem.state = isStartOnBootEnabled() ? .on : .off
        menu.addItem(bootItem)

        let logItem = NSMenuItem(title: "Open Server Log", action: #selector(menuOpenLog), keyEquivalent: "")
        logItem.target = self
        menu.addItem(logItem)

        menu.addItem(NSMenuItem.separator())

        let stopQuitItem = NSMenuItem(title: "Stop Server & Quit", action: #selector(menuStopServerAndQuit), keyEquivalent: "")
        stopQuitItem.target = self
        menu.addItem(stopQuitItem)
    }

    // MARK: - Window / Menu Actions

    private func activeWindowController() -> StudioWindowController? {
        if let keyWin = NSApp.keyWindow ?? NSApp.mainWindow,
           let ctrl = windowControllers.values.first(where: { $0.window === keyWin }) {
            return ctrl
        }
        if let targetID = windowHistory.reopenTargetID() {
            return windowControllers[targetID]
        }
        return nil
    }

    @discardableResult
    private func focusMostRecentWindowIfAny() -> Bool {
        while let targetID = windowHistory.reopenTargetID() {
            guard let controller = windowControllers[targetID], let win = controller.window else {
                windowControllers.removeValue(forKey: targetID)
                windowHistory.unregister(id: targetID)
                continue
            }
            if win.isMiniaturized {
                win.deminiaturize(nil)
            }
            activateApp()
            win.makeKeyAndOrderFront(nil)
            return true
        }
        return false
    }

    @objc private func menuShowStudioWindow() {
        handleReopenRequest()
    }

    @objc private func menuNewWindow() {
        let preferredID = activeWindowController()?.id
        if let targetURL = windowHistory.newWindowServerURL(preferredActiveID: preferredID) {
            if targetURL == localURLString {
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    self?.startOrOpenLocalSync(mode: .newWindow)
                }
            } else {
                openStudio(targetURL: targetURL, mode: .newWindow)
            }
            return
        }
        if !pinnedRemoteURL.isEmpty {
            openStudio(targetURL: pinnedRemoteURL, mode: .newWindow)
            return
        }
        ensureServerAndOpenWebApp(mode: .newWindow)
    }

    @objc private func menuNewWindowOnServer() {
        chooseServerWithPicker(mode: .newWindow)
    }

    @objc private func menuChooseServer() {
        let targetWinID = activeWindowController()?.id
        chooseServerWithPicker(mode: .switchActiveWindow(targetWinID))
    }

    private func chooseServerWithPicker(mode: ServerChoiceMode) {
        if launchInFlight { return }
        launchInFlight = true
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let found = self.discoverServersSync()
            DispatchQueue.main.async {
                self.launchInFlight = false
                self.promptAndConnectServer(discovered: found, mode: mode)
            }
        }
    }

    @objc private func menuOpenActiveInBrowser() {
        let dest = activeWindowController()?.currentURLString ?? studioURLString
        if let url = URL(string: dest) {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func menuReload() {
        activeWindowController()?.reload(fromOrigin: false)
    }

    @objc private func menuForceReload() {
        activeWindowController()?.reload(fromOrigin: true)
    }

    @objc private func menuZoomIn() {
        activeWindowController()?.zoomIn()
    }

    @objc private func menuZoomOut() {
        activeWindowController()?.zoomOut()
    }

    @objc private func menuResetZoom() {
        activeWindowController()?.resetZoom()
    }

    @objc private func menuOpenTailnet() {
        if let url = resolveTailnetURL() {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func menuRestartServer() {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            self.restartServerSync()
            if self.waitForServerReady(timeoutSec: 20.0) {
                DispatchQueue.main.async {
                    let localWindows = self.windowControllers.values.filter {
                        WindowHistory.normalizeServerURL($0.serverURL) == self.localURLString
                    }
                    if localWindows.isEmpty {
                        self.openStudio(targetURL: self.localURLString, mode: .openOrFocus)
                    } else {
                        for wc in localWindows {
                            wc.reload(fromOrigin: false)
                        }
                    }
                }
            } else {
                DispatchQueue.main.async {
                    self.showStartupFailureAlert(message: "LED Mapping Studio did not respond on 127.0.0.1:\(self.port) after restart.")
                }
            }
        }
    }

    @objc private func menuToggleStartOnBoot() {
        let currentlyEnabled = isStartOnBootEnabled()
        setStartOnBoot(enabled: !currentlyEnabled)
    }

    @objc private func menuOpenLog() {
        let logURL = URL(fileURLWithPath: logPath)
        if !FileManager.default.fileExists(atPath: logPath) {
            FileManager.default.createFile(atPath: logPath, contents: nil)
        }
        NSWorkspace.shared.open(logURL)
    }

    @objc private func menuStopServerAndQuit() {
        stopServerSync()
        NSApp.terminate(nil)
    }

    // MARK: - Server Management

    private func ensureServerAndOpenWebApp(mode: ServerChoiceMode = .openOrFocus) {
        if !pinnedRemoteURL.isEmpty {
            openStudio(targetURL: pinnedRemoteURL, mode: mode)
            return
        }
        if launchInFlight { return }
        launchInFlight = true
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            defer {
                DispatchQueue.main.async { self.launchInFlight = false }
            }

            // 1. Honor remembered server choice if healthy
            if let saved = self.currentRemoteURL ?? UserDefaults.standard.string(forKey: self.prefServerKey), !saved.isEmpty {
                if saved == "local" {
                    self.startOrOpenLocalSync(mode: mode)
                    return
                }
                if self.probeStudioEndpoint(baseURL: saved, timeoutSec: 1.5) != nil {
                    self.activeURLOverride = saved
                    DispatchQueue.main.async { self.openStudio(targetURL: saved, mode: mode) }
                    return
                }
            }

            // 2. Auto-discover local + LAN Bonjour + Tailnet Studio servers in parallel
            let discovered = self.discoverServersSync()
            let remoteServers = discovered.filter { !$0.isLocal }
            if remoteServers.isEmpty, discovered.contains(where: { $0.isLocal }) {
                // Only an already-running local server exists -> connect to it directly.
                self.activeURLOverride = self.localURLString
                DispatchQueue.main.async {
                    self.openStudio(targetURL: self.localURLString, mode: mode)
                }
                return
            }

            // 3. Always show the server picker when remote servers exist OR no server is running
            //    (never silently auto-spawn a local server, which can collide on DDP with a remote host).
            DispatchQueue.main.async {
                self.promptAndConnectServer(discovered: discovered, mode: mode)
            }
        }
    }

    private func startOrOpenLocalSync(mode: ServerChoiceMode) {
        guard clientURL.isEmpty && pinnedRemoteURL.isEmpty else { return }
        activeURLOverride = localURLString
        if !isServerHealthy() {
            startServerSync()
            if !waitForServerReady(timeoutSec: 25.0) {
                DispatchQueue.main.async {
                    self.showStartupFailureAlert(message: "LED Mapping Studio server failed to start on 127.0.0.1:\(self.port).")
                }
                return
            }
        }
        DispatchQueue.main.async {
            self.openStudio(targetURL: self.localURLString, mode: mode)
        }
    }

    private static let keyChangedPrefix = "key-changed:"

    private func probeStudioEndpoint(baseURL: String, timeoutSec: Double = 1.2) -> String? {
        let clean = WindowHistory.normalizeServerURL(baseURL)
        guard let url = URL(string: "\(clean)/api/status") else { return nil }
        let sem = DispatchSemaphore(value: 0)
        var bootId: String? = nil
        var req = URLRequest(url: url)
        req.timeoutInterval = timeoutSec
        let task = probeSession.dataTask(with: req) { data, resp, err in
            if let http = resp as? HTTPURLResponse, http.statusCode == 200,
               let data,
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let bid = obj["server_boot_id"] as? String, !bid.isEmpty {
                bootId = bid
            } else if (err as NSError?)?.code == NSURLErrorCancelled {
                // PrivateLANTLSDelegate refused the key. Report the server as present so a window load shows why.
                bootId = Self.keyChangedPrefix + clean
            }
            sem.signal()
        }
        task.resume()
        _ = sem.wait(timeout: .now() + timeoutSec + 0.3)
        return bootId
    }

    private func discoverServersSync() -> [DiscoveredServer] {
        var candidates: [(label: String, url: String, isLocal: Bool, via: String)] = [
            ("This Mac (127.0.0.1:\(port))", localURLString, true, "Local"),
        ]
        var seen = Set<String>([localURLString])

        if !clientURL.isEmpty { candidates.removeAll() }
        let recents = [clientURL, currentRemoteURL ?? ""] + (UserDefaults.standard.stringArray(forKey: recentServersKey) ?? [])
        for raw in recents {
            let clean = WindowHistory.normalizeServerURL(raw)
            if !clean.isEmpty, seen.insert(clean).inserted {
                let host = URL(string: clean)?.host ?? clean
                candidates.append((host, clean, false, "Saved"))
            }
        }

        let discGroup = DispatchGroup()
        let discLock = NSLock()

        discGroup.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            let bonjourHits = BonjourStudioFinder().search(timeoutSec: 1.1)
            discLock.lock()
            for hit in bonjourHits {
                if seen.insert(hit.url).inserted {
                    candidates.append((hit.label, hit.url, false, hit.via))
                }
            }
            discLock.unlock()
            discGroup.leave()
        }

        discGroup.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            let env = self.buildEnvironment()
            if let obj = self.tailscaleStatusJSON(env: env),
               let peers = obj["Peer"] as? [String: Any] {
                discLock.lock()
                for (_, rawPeer) in peers {
                    guard let peer = rawPeer as? [String: Any],
                          (peer["Online"] as? Bool) == true,
                          let rawDns = peer["DNSName"] as? String else {
                        continue
                    }
                    let dns = rawDns.trimmingCharacters(in: CharacterSet(charactersIn: " .\n\r\t")).lowercased()
                    guard !dns.isEmpty else { continue }
                    let url = "https://\(dns)"
                    if seen.insert(url).inserted {
                        let hostName = (peer["HostName"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
                        let label = (hostName?.isEmpty == false) ? "\(hostName!) (\(dns))" : dns
                        candidates.append((label, url, false, "Tailnet"))
                    }
                }
                discLock.unlock()
            }
            discGroup.leave()
        }
        _ = discGroup.wait(timeout: .now() + 1.8)
        discLock.lock()
        let snapshot = candidates
        discLock.unlock()

        let group = DispatchGroup()
        let lock = NSLock()
        var live: [DiscoveredServer] = []
        for cand in snapshot {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                if let bid = self.probeStudioEndpoint(baseURL: cand.url, timeoutSec: 1.0) {
                    lock.lock()
                    let label = bid.hasPrefix(Self.keyChangedPrefix) ? "\(cand.label) (security key changed)" : cand.label
                    live.append(DiscoveredServer(label: label, url: cand.url, isLocal: cand.isLocal, bootId: bid, via: cand.via))
                    lock.unlock()
                }
                group.leave()
            }
        }
        _ = group.wait(timeout: .now() + 2.0)

        // Deduplicate by server_boot_id (prefer Local > CA-trusted HTTPS > self-signed LAN HTTPS > HTTP)
        func urlRank(_ srv: DiscoveredServer) -> Int {
            if srv.isLocal { return 4 }
            if srv.url.hasPrefix("https://") {
                let host = URL(string: srv.url)?.host ?? ""
                return WindowHistory.isPrivateLANHost(host) ? 2 : 3
            }
            return 1
        }
        var byBoot: [String: DiscoveredServer] = [:]
        lock.lock()
        let responses = live
        lock.unlock()
        for srv in responses {
            if let existing = byBoot[srv.bootId] {
                if urlRank(srv) > urlRank(existing) {
                    byBoot[srv.bootId] = srv
                }
            } else {
                byBoot[srv.bootId] = srv
            }
        }
        var deduped = Array(byBoot.values)
        deduped.sort { a, b in
            if a.isLocal != b.isLocal { return !a.isLocal }
            return a.label.localizedCaseInsensitiveCompare(b.label) == .orderedAscending
        }
        return deduped
    }

    private func promptAndConnectServer(discovered: [DiscoveredServer], mode: ServerChoiceMode) {
        activateApp()
        let alert = NSAlert()
        alert.alertStyle = .informational
        switch mode {
        case .newWindow:
            alert.messageText = "Open New Window on Studio Server"
        case .switchActiveWindow, .openOrFocus:
            alert.messageText = "Choose LED Mapping Studio Server"
        }
        alert.informativeText = discovered.isEmpty
            ? "No running Studio servers were found on Wi-Fi or Tailnet. Start a local server on this Mac or enter a remote server URL."
            : "Found \(discovered.count) live Studio server\(discovered.count == 1 ? "" : "s") on your network. Pick one to connect to, or start a local server on this Mac."

        if !clientURL.isEmpty {
            alert.informativeText = discovered.isEmpty
                ? "No Studio servers responded. Check Wi-Fi or Tailscale, or enter a server URL."
                : "Choose a live server on Wi-Fi or Tailscale. This Mac only controls the show."
        }
        let popup = NSPopUpButton(frame: NSRect(x: 0, y: 28, width: 380, height: 26), pullsDown: false)
        var optionValues: [String] = []
        for srv in discovered {
            let title = srv.isLocal ? "● \(srv.label) — Running Locally" : "● \(srv.label) — \(srv.via)"
            popup.addItem(withTitle: title)
            optionValues.append(srv.isLocal ? "local" : srv.url)
        }
        if clientURL.isEmpty && !discovered.contains(where: { $0.isLocal }) {
            popup.addItem(withTitle: "Start Local Server on This Mac (127.0.0.1:\(port))")
            optionValues.append("local")
        }
        popup.addItem(withTitle: "Enter Custom Server URL...")
        optionValues.append("custom")

        if let current = activeWindowController()?.serverURL ?? currentRemoteURL,
           let selected = optionValues.firstIndex(of: current) {
            popup.selectItem(at: selected)
        }
        let rememberCheck = NSButton(
            checkboxWithTitle: "Use this server by default",
            target: nil,
            action: nil
        )
        rememberCheck.frame = NSRect(x: 0, y: 0, width: 380, height: 20)
        rememberCheck.state = .off

        let accessory = NSView(frame: NSRect(x: 0, y: 0, width: 380, height: 58))
        accessory.addSubview(popup)
        accessory.addSubview(rememberCheck)
        alert.accessoryView = accessory
        alert.addButton(withTitle: "Connect")
        alert.addButton(withTitle: "Cancel")

        guard alert.runModal() == .alertFirstButtonReturn else { return }
        let idx = popup.indexOfSelectedItem
        guard idx >= 0, idx < optionValues.count else { return }
        var choice = optionValues[idx]

        if choice == "custom" {
            let inputAlert = NSAlert()
            inputAlert.messageText = "Connect to Remote Studio Server"
            inputAlert.informativeText = "Enter the server URL (e.g. https://host.tailnet.ts.net or http://<host>:8780):"
            let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 340, height: 24))
            field.placeholderString = "https://..."
            inputAlert.accessoryView = field
            inputAlert.addButton(withTitle: "Connect")
            inputAlert.addButton(withTitle: "Cancel")
            inputAlert.window.initialFirstResponder = field
            guard inputAlert.runModal() == .alertFirstButtonReturn else { return }
            let raw = WindowHistory.normalizeServerURL(field.stringValue)
            guard let url = URL(string: raw), let scheme = url.scheme?.lowercased(),
                  ["http", "https"].contains(scheme), url.host != nil,
                  url.user == nil, url.password == nil else {
                let warning = NSAlert()
                warning.messageText = "Enter an HTTP or HTTPS Studio URL."
                warning.runModal()
                return
            }
            choice = raw
            var recents = UserDefaults.standard.stringArray(forKey: recentServersKey) ?? []
            if !recents.contains(choice) {
                recents.insert(choice, at: 0)
                UserDefaults.standard.set(Array(recents.prefix(8)), forKey: recentServersKey)
            }
        }

        if rememberCheck.state == .on {
            UserDefaults.standard.set(choice, forKey: prefServerKey)
        } else if clientURL.isEmpty {
            UserDefaults.standard.removeObject(forKey: prefServerKey)
        }

        if choice == "local" {
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                self?.startOrOpenLocalSync(mode: mode)
            }
        } else {
            activeURLOverride = choice
            openStudio(targetURL: choice, mode: mode)
        }
    }

    private func isServerHealthy() -> Bool {
        let sem = DispatchSemaphore(value: 0)
        var ok = false
        var req = URLRequest(url: statusURL)
        req.timeoutInterval = 1.2
        let task = URLSession.shared.dataTask(with: req) { _, resp, _ in
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                ok = true
            }
            sem.signal()
        }
        task.resume()
        _ = sem.wait(timeout: .now() + 1.5)
        return ok
    }

    private func waitForServerReady(timeoutSec: Double) -> Bool {
        let deadline = Date().addingTimeInterval(timeoutSec)
        while Date() < deadline {
            if isServerHealthy() { return true }
            Thread.sleep(forTimeInterval: 0.25)
        }
        return false
    }

    private func hasLaunchAgentPlist() -> Bool {
        FileManager.default.fileExists(atPath: plistPath)
    }

    private func isStartOnBootEnabled() -> Bool {
        guard let dict = NSDictionary(contentsOfFile: plistPath) as? [String: Any] else {
            return false
        }
        return (dict["RunAtLoad"] as? Bool) ?? false
    }

    private func setStartOnBoot(enabled: Bool) {
        if hasLaunchAgentPlist() {
            if let mutable = NSMutableDictionary(contentsOfFile: plistPath) {
                mutable["RunAtLoad"] = enabled
                mutable["KeepAlive"] = enabled
                mutable.write(toFile: plistPath, atomically: true)
            }
        } else if enabled {
            writeLaunchAgentPlist(runAtLoad: true)
        }
        _ = runCommand("/bin/launchctl", ["bootout", "\(guiDomain)/\(agentLabel)"])
        if enabled {
            _ = runCommand("/bin/launchctl", ["bootstrap", guiDomain, plistPath])
        }
    }

    private func writeLaunchAgentPlist(runAtLoad: Bool) {
        let runScript = "\(repoRoot)/scripts/run-server.sh"
        let plist: [String: Any] = [
            "Label": agentLabel,
            "ProgramArguments": ["/bin/bash", runScript],
            "WorkingDirectory": repoRoot,
            "RunAtLoad": runAtLoad,
            "KeepAlive": runAtLoad,
            "StandardOutPath": logPath,
            "StandardErrorPath": logPath,
            "ProcessType": "Interactive",
        ]
        let dir = (plistPath as NSString).deletingLastPathComponent
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        (plist as NSDictionary).write(toFile: plistPath, atomically: true)
    }

    private func startServerSync() {
        guard clientURL.isEmpty && pinnedRemoteURL.isEmpty else { return }
        if hasLaunchAgentPlist() {
            let isLoaded = runCommand("/bin/launchctl", ["print", "\(guiDomain)/\(agentLabel)"]).status == 0
            if !isLoaded {
                _ = runCommand("/bin/launchctl", ["bootstrap", guiDomain, plistPath])
            }
            _ = runCommand("/bin/launchctl", ["kickstart", "\(guiDomain)/\(agentLabel)"])
            return
        }

        let runScript = "\(repoRoot)/scripts/run-server.sh"
        guard FileManager.default.isExecutableFile(atPath: runScript) else { return }

        let logDir = (logPath as NSString).deletingLastPathComponent
        try? FileManager.default.createDirectory(atPath: logDir, withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: logPath) {
            FileManager.default.createFile(atPath: logPath, contents: nil)
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/bash")
        proc.arguments = [runScript]
        proc.currentDirectoryURL = URL(fileURLWithPath: repoRoot)
        proc.environment = buildEnvironment()
        if let fh = FileHandle(forWritingAtPath: logPath) {
            fh.seekToEndOfFile()
            proc.standardOutput = fh
            proc.standardError = fh
        }
        try? proc.run()
        self.managedProcess = proc
    }

    private func restartServerSync() {
        if hasLaunchAgentPlist() {
            let isLoaded = runCommand("/bin/launchctl", ["print", "\(guiDomain)/\(agentLabel)"]).status == 0
            if !isLoaded {
                _ = runCommand("/bin/launchctl", ["bootstrap", guiDomain, plistPath])
            }
            _ = runCommand("/bin/launchctl", ["kickstart", "-k", "\(guiDomain)/\(agentLabel)"])
            return
        }
        if let proc = managedProcess, proc.isRunning {
            proc.terminate()
            proc.waitUntilExit()
        }
        managedProcess = nil
        Thread.sleep(forTimeInterval: 0.5)
        startServerSync()
    }

    private func stopServerSync() {
        if hasLaunchAgentPlist() {
            _ = runCommand("/bin/launchctl", ["bootout", "\(guiDomain)/\(agentLabel)"])
        }
        if let proc = managedProcess, proc.isRunning {
            proc.terminate()
            proc.waitUntilExit()
        }
        managedProcess = nil
    }

    // MARK: - Window Creation & Routing

    private func openStudio(targetURL: String, mode: ServerChoiceMode) {
        let dest = WindowHistory.normalizeServerURL(targetURL)
        if isNativeWindowMode {
            switch mode {
            case .openOrFocus:
                if focusMostRecentWindowIfAny() { return }
                openNativeWindow(targetURL: dest, isNewWindow: false)
            case .newWindow:
                openNativeWindow(targetURL: dest, isNewWindow: true)
            case .switchActiveWindow(let winID):
                if let winID, let controller = windowControllers[winID] {
                    controller.load(serverURL: dest)
                    windowHistory.updateServerURL(id: winID, serverURL: dest)
                    if let win = controller.window {
                        if win.isMiniaturized { win.deminiaturize(nil) }
                        activateApp()
                        win.makeKeyAndOrderFront(nil)
                    }
                } else if let mruID = windowHistory.reopenTargetID(), let controller = windowControllers[mruID] {
                    controller.load(serverURL: dest)
                    windowHistory.updateServerURL(id: mruID, serverURL: dest)
                    if let win = controller.window {
                        if win.isMiniaturized { win.deminiaturize(nil) }
                        activateApp()
                        win.makeKeyAndOrderFront(nil)
                    }
                } else {
                    openNativeWindow(targetURL: dest, isNewWindow: false)
                }
            }
            return
        }

        // Legacy fallback modes (browser / chrome-app)
        openExternalBrowserOrChromeApp(targetURL: dest)
    }

    private func openNativeWindow(targetURL: String, isNewWindow: Bool) {
        let isPrimary = windowControllers.isEmpty && !isNewWindow
        let cascadeFrom = activeWindowController()?.window
        let controller = StudioWindowController(
            serverURL: targetURL,
            isPrimary: isPrimary,
            cascadeFrom: isPrimary ? nil : cascadeFrom
        )
        let cid = controller.id
        controller.onDidActivate = { [weak self] id in
            self?.windowHistory.markActive(id: id)
        }
        controller.onWillClose = { [weak self] id in
            self?.windowControllers.removeValue(forKey: id)
            self?.windowHistory.unregister(id: id)
        }
        controller.onOpenNewWindow = { [weak self] url in
            self?.openNativeWindow(targetURL: url, isNewWindow: true)
        }
        controller.onRequestRetry = { [weak self] id in
            guard let self, let ctrl = self.windowControllers[id] else { return }
            if self.clientURL.isEmpty && self.pinnedRemoteURL.isEmpty && WindowHistory.normalizeServerURL(ctrl.serverURL) == self.localURLString {
                DispatchQueue.global(qos: .userInitiated).async {
                    if !self.isServerHealthy() {
                        self.startServerSync()
                        _ = self.waitForServerReady(timeoutSec: 20.0)
                    }
                    DispatchQueue.main.async {
                        ctrl.load(serverURL: self.localURLString)
                    }
                }
            } else {
                ctrl.load(serverURL: ctrl.serverURL)
            }
        }
        controller.onRequestSwitchServer = { [weak self] id in
            self?.chooseServerWithPicker(mode: .switchActiveWindow(id))
        }

        windowControllers[cid] = controller
        windowHistory.register(id: cid, serverURL: targetURL)
        activateApp()
        controller.showWindow(nil)
        controller.window?.makeKeyAndOrderFront(nil)
    }

    private func openExternalBrowserOrChromeApp(targetURL: String) {
        let chromeBin = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        if openMode == "chrome-app", FileManager.default.isExecutableFile(atPath: chromeBin) {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: chromeBin)
            proc.arguments = ["--app=\(targetURL)"]
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
            if (try? proc.run()) != nil { return }
        }
        if let url = URL(string: targetURL) {
            NSWorkspace.shared.open(url)
        }
    }

    private func tailscaleStatusJSON(env: [String: String]) -> [String: Any]? {
        let attempts: [[String]] = {
            var cmds = [["tailscale", "status", "--json"]]
            let brewSocket = "/var/run/tailscaled.socket"
            if FileManager.default.fileExists(atPath: brewSocket) {
                cmds.append(["tailscale", "--socket=\(brewSocket)", "status", "--json"])
            }
            return cmds
        }()
        for args in attempts {
            let res = runCommand("/usr/bin/env", args, env: env)
            guard res.status == 0,
                  let idx = res.stdout.firstIndex(of: "{"),
                  let data = String(res.stdout[idx...]).data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                continue
            }
            if (obj["BackendState"] as? String) == "Running" {
                return obj
            }
        }
        return nil
    }

    private func resolveTailnetURL() -> URL? {
        let env = buildEnvironment()
        guard let obj = tailscaleStatusJSON(env: env),
              let selfObj = obj["Self"] as? [String: Any],
              let rawDns = selfObj["DNSName"] as? String else {
            return nil
        }
        let dns = rawDns.trimmingCharacters(in: CharacterSet(charactersIn: " .\n\r\t")).lowercased()
        guard !dns.isEmpty else { return nil }
        return URL(string: "https://\(dns)")
    }

    private func showStartupFailureAlert(message: String) {
        activateApp()
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "LED Mapping Studio"
        alert.informativeText = "\(message)\n\nCheck \(logPath) for details."
        alert.addButton(withTitle: "Open Log")
        alert.addButton(withTitle: "Dismiss")
        if alert.runModal() == .alertFirstButtonReturn {
            menuOpenLog()
        }
    }

    @discardableResult
    private func runCommand(_ path: String, _ args: [String], env: [String: String]? = nil) -> (status: Int32, stdout: String) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: path)
        proc.arguments = args
        if let env { proc.environment = env }
        let outPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.nullDevice
        do {
            try proc.run()
            // Large tailnets can fill the pipe before the status process exits.
            let data = outPipe.fileHandleForReading.readDataToEndOfFile()
            proc.waitUntilExit()
            return (proc.terminationStatus, String(data: data, encoding: .utf8) ?? "")
        } catch {
            return (-1, "")
        }
    }
}
