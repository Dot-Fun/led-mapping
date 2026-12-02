import AppKit
import Foundation

final class LauncherAppDelegate: NSObject, NSApplicationDelegate {
    private struct DiscoveredServer {
        let label: String
        let url: String
        let isLocal: Bool
        let bootId: String
        let via: String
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

    private let repoRoot: String
    private let port: Int
    private let openMode: String
    private let pinnedRemoteURL: String
    private var activeURLOverride: String?
    private let agentLabel: String
    private let plistPath: String
    private let logPath: String
    private var managedProcess: Process?
    private var launchInFlight = false

    private let prefServerKey = "LEDMapPreferredServer"
    private let recentServersKey = "LEDMapRecentServers"

    override init() {
        let info = Bundle.main.infoDictionary ?? [:]
        let env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        self.repoRoot = env["LEDMAP_REPO_ROOT"] ?? (info["LEDMapRepoRoot"] as? String) ?? ""
        self.port = Int(env["LEDMAP_PORT"] ?? "") ?? (info["LEDMapPort"] as? Int) ?? 8780
        self.openMode = (env["LEDMAP_OPEN_MODE"] ?? (info["LEDMapOpenMode"] as? String) ?? "app").lowercased()
        let rawRemote = (env["LEDMAP_REMOTE_URL"] ?? (info["LEDMapRemoteURL"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        self.pinnedRemoteURL = rawRemote.hasSuffix("/") ? String(rawRemote.dropLast()) : rawRemote
        self.agentLabel = (info["LEDMapLaunchAgentLabel"] as? String) ?? "co.dotfun.led-mapping-studio"
        self.plistPath = "\(home)/Library/LaunchAgents/\(self.agentLabel).plist"
        self.logPath = "\(home)/Library/Logs/led-mapping-studio.log"
        super.init()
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
        return nil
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

    func applicationDidFinishLaunching(_ notification: Notification) {
        ensureServerAndOpenWebApp()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        ensureServerAndOpenWebApp()
        return true
    }

    func applicationDockMenu(_ sender: NSApplication) -> NSMenu? {
        let menu = NSMenu()

        if let remote = currentRemoteURL {
            let hostLabel = URL(string: remote)?.host ?? remote
            let openItem = NSMenuItem(title: "Open Remote Studio (\(hostLabel))", action: #selector(menuOpenStudio), keyEquivalent: "")
            openItem.target = self
            menu.addItem(openItem)

            let browserItem = NSMenuItem(title: "Open in Default Browser", action: #selector(menuOpenRemoteInBrowser), keyEquivalent: "")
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

        let openItem = NSMenuItem(title: "Open Studio Web App", action: #selector(menuOpenStudio), keyEquivalent: "")
        openItem.target = self
        menu.addItem(openItem)

        let switchItem = NSMenuItem(title: "Switch Server...", action: #selector(menuChooseServer), keyEquivalent: "")
        switchItem.target = self
        menu.addItem(switchItem)

        if let tailnetURL = resolveTailnetURL() {
            let tsItem = NSMenuItem(title: "Open Tailnet URL (\(tailnetURL.host ?? "Tailnet"))", action: #selector(menuOpenTailnet), keyEquivalent: "")
            tsItem.target = self
            menu.addItem(tsItem)
        }

        menu.addItem(NSMenuItem.separator())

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

        return menu
    }

    // MARK: - Dock Menu Actions

    @objc private func menuOpenStudio() {
        ensureServerAndOpenWebApp()
    }

    @objc private func menuOpenRemoteInBrowser() {
        if let url = URL(string: studioURLString) {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func menuChooseServer() {
        if launchInFlight { return }
        launchInFlight = true
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let found = self.discoverServersSync()
            DispatchQueue.main.async {
                self.launchInFlight = false
                self.promptAndConnectServer(discovered: found)
            }
        }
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
                DispatchQueue.main.async { self.openWebApp() }
            } else {
                DispatchQueue.main.async {
                    self.showStartupFailureAlert(message: "LED Mapping Studio did not respond on 127.0.0.1:\(self.port) after restart.")
                }
            }
        }
    }

    @objc private func menuToggleStartOnBoot() {
        let currentlyEnabled = isStartOnBootEnabled()
        if currentlyEnabled {
            setStartOnBoot(enabled: false)
        } else {
            setStartOnBoot(enabled: true)
        }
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

    private func ensureServerAndOpenWebApp() {
        if !pinnedRemoteURL.isEmpty {
            openWebApp(targetURL: pinnedRemoteURL)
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
            if let saved = UserDefaults.standard.string(forKey: self.prefServerKey), !saved.isEmpty {
                if saved == "local" {
                    self.startOrOpenLocalSync()
                    return
                }
                if self.probeStudioEndpoint(baseURL: saved, timeoutSec: 1.5) != nil {
                    self.activeURLOverride = saved
                    DispatchQueue.main.async { self.openWebApp(targetURL: saved) }
                    return
                }
            }

            // 2. Auto-discover local + Tailnet Studio servers in parallel
            let discovered = self.discoverServersSync()
            let remoteServers = discovered.filter { !$0.isLocal }
            if !remoteServers.isEmpty {
                DispatchQueue.main.async {
                    self.promptAndConnectServer(discovered: discovered)
                }
                return
            }

            // 3. No remote servers found -> start/open local server automatically
            self.startOrOpenLocalSync()
        }
    }

    private func startOrOpenLocalSync() {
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
            self.openWebApp(targetURL: self.localURLString)
        }
    }

    private func probeStudioEndpoint(baseURL: String, timeoutSec: Double = 1.2) -> String? {
        let clean = baseURL.hasSuffix("/") ? String(baseURL.dropLast()) : baseURL
        guard let url = URL(string: "\(clean)/api/status") else { return nil }
        let sem = DispatchSemaphore(value: 0)
        var bootId: String? = nil
        var req = URLRequest(url: url)
        req.timeoutInterval = timeoutSec
        let task = URLSession.shared.dataTask(with: req) { data, resp, _ in
            if let http = resp as? HTTPURLResponse, http.statusCode == 200,
               let data,
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let bid = obj["server_boot_id"] as? String, !bid.isEmpty {
                bootId = bid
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

        // Saved recent remote servers
        let recents = (UserDefaults.standard.stringArray(forKey: recentServersKey) ?? [])
        for raw in recents {
            let clean = raw.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
            if !clean.isEmpty, seen.insert(clean).inserted {
                let host = URL(string: clean)?.host ?? clean
                candidates.append((host, clean, false, "Saved"))
            }
        }

        // Run Wi-Fi/LAN Bonjour (_ledmap._tcp.local.) + Tailnet peer discovery in parallel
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
            let res = self.runCommand("/usr/bin/env", ["tailscale", "status", "--json"], env: env)
            if res.status == 0,
               let idx = res.stdout.firstIndex(of: "{"),
               let data = String(res.stdout[idx...]).data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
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

        let group = DispatchGroup()
        let lock = NSLock()
        var live: [DiscoveredServer] = []
        for cand in candidates {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                if let bid = self.probeStudioEndpoint(baseURL: cand.url, timeoutSec: 1.0) {
                    lock.lock()
                    live.append(DiscoveredServer(label: cand.label, url: cand.url, isLocal: cand.isLocal, bootId: bid, via: cand.via))
                    lock.unlock()
                }
                group.leave()
            }
        }
        _ = group.wait(timeout: .now() + 2.0)

        // Deduplicate by server_boot_id (prefer Local > HTTPS > HTTP)
        var byBoot: [String: DiscoveredServer] = [:]
        for srv in live {
            if let existing = byBoot[srv.bootId] {
                let preferNew = (srv.isLocal && !existing.isLocal)
                    || (!existing.isLocal && srv.url.hasPrefix("https://") && !existing.url.hasPrefix("https://"))
                if preferNew {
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

    private func promptAndConnectServer(discovered: [DiscoveredServer]) {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = "Choose LED Mapping Studio Server"
        alert.informativeText = discovered.isEmpty
            ? "No running Studio servers were found on Wi-Fi or Tailnet. Start a local server on this Mac or enter a remote server URL."
            : "Found \(discovered.count) live Studio server\(discovered.count == 1 ? "" : "s") on your network. Pick one to connect to, or start a local server on this Mac."

        let popup = NSPopUpButton(frame: NSRect(x: 0, y: 28, width: 380, height: 26), pullsDown: false)
        var optionValues: [String] = []
        for srv in discovered {
            let title = srv.isLocal ? "● \(srv.label) — Running Locally" : "● \(srv.label) — \(srv.via)"
            popup.addItem(withTitle: title)
            optionValues.append(srv.isLocal ? "local" : srv.url)
        }
        if !discovered.contains(where: { $0.isLocal }) {
            popup.addItem(withTitle: "Start Local Server on This Mac (127.0.0.1:\(port))")
            optionValues.append("local")
        }
        popup.addItem(withTitle: "Enter Custom Server URL...")
        optionValues.append("custom")

        let rememberCheck = NSButton(checkboxWithTitle: "Remember this server (change anytime via Dock right-click → Switch Server)", target: nil, action: nil)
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
            inputAlert.informativeText = "Enter the server URL (e.g. https://host.tailnet.ts.net or http://192.168.0.10:8780):"
            let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 340, height: 24))
            field.placeholderString = "https://..."
            inputAlert.accessoryView = field
            inputAlert.addButton(withTitle: "Connect")
            inputAlert.addButton(withTitle: "Cancel")
            guard inputAlert.runModal() == .alertFirstButtonReturn else { return }
            let raw = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !raw.isEmpty else { return }
            choice = raw.hasSuffix("/") ? String(raw.dropLast()) : raw
            var recents = UserDefaults.standard.stringArray(forKey: recentServersKey) ?? []
            if !recents.contains(choice) {
                recents.insert(choice, at: 0)
                UserDefaults.standard.set(Array(recents.prefix(8)), forKey: recentServersKey)
            }
        }

        if rememberCheck.state == .on {
            UserDefaults.standard.set(choice, forKey: prefServerKey)
        } else {
            UserDefaults.standard.removeObject(forKey: prefServerKey)
        }

        if choice == "local" {
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                self?.startOrOpenLocalSync()
            }
        } else {
            activeURLOverride = choice
            openWebApp(targetURL: choice)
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
        // Reload LaunchAgent so launchd picks up RunAtLoad/KeepAlive changes cleanly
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
        if hasLaunchAgentPlist() {
            // Ensure service is loaded and running under launchd
            let isLoaded = runCommand("/bin/launchctl", ["print", "\(guiDomain)/\(agentLabel)"]).status == 0
            if !isLoaded {
                _ = runCommand("/bin/launchctl", ["bootstrap", guiDomain, plistPath])
            }
            _ = runCommand("/bin/launchctl", ["kickstart", "\(guiDomain)/\(agentLabel)"])
            return
        }

        // Fallback: start scripts/run-server.sh directly in a managed background process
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
        stopServerSync()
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

    // MARK: - Web App Launch

    private func openWebApp(targetURL: String? = nil) {
        let dest = targetURL ?? studioURLString
        let chromeApp = "/Applications/Google Chrome.app"
        let chromeBin = "\(chromeApp)/Contents/MacOS/Google Chrome"
        if openMode == "app", FileManager.default.isExecutableFile(atPath: chromeBin) {
            // Focus existing Chrome app window for dest if already open
            if focusExistingChromeAppWindow(targetURL: dest) {
                return
            }
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: chromeBin)
            proc.arguments = ["--app=\(dest)"]
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
            do {
                try proc.run()
                return
            } catch {
                // Fall through to default browser
            }
        }
        if let url = URL(string: dest) {
            NSWorkspace.shared.open(url)
        }
    }

    private func focusExistingChromeAppWindow(targetURL: String? = nil) -> Bool {
        let dest = targetURL ?? studioURLString
        let script = """
        tell application "System Events"
          if not (exists process "Google Chrome") then return "no"
        end tell
        tell application "Google Chrome"
          repeat with w in windows
            try
              repeat with t in tabs of w
                if (URL of t) starts with "\(dest)" then
                  set index of w to 1
                  activate
                  return "yes"
                end if
              end repeat
            end try
          end repeat
        end tell
        return "no"
        """
        let res = runCommand("/usr/bin/osascript", ["-e", script])
        return res.status == 0 && res.stdout.trimmingCharacters(in: .whitespacesAndNewlines) == "yes"
    }

    private func resolveTailnetURL() -> URL? {
        let env = buildEnvironment()
        let res = runCommand("/usr/bin/env", ["tailscale", "status", "--json"], env: env)
        guard res.status == 0,
              let idx = res.stdout.firstIndex(of: "{"),
              let data = String(res.stdout[idx...]).data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let selfObj = obj["Self"] as? [String: Any],
              let rawDns = selfObj["DNSName"] as? String else {
            return nil
        }
        let dns = rawDns.trimmingCharacters(in: CharacterSet(charactersIn: " .\n\r\t")).lowercased()
        guard !dns.isEmpty else { return nil }
        return URL(string: "https://\(dns)")
    }

    private func showStartupFailureAlert(message: String) {
        NSApp.activate(ignoringOtherApps: true)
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
            proc.waitUntilExit()
            let data = outPipe.fileHandleForReading.readDataToEndOfFile()
            return (proc.terminationStatus, String(data: data, encoding: .utf8) ?? "")
        } catch {
            return (-1, "")
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = LauncherAppDelegate()
app.delegate = delegate
app.run()
