import AppKit
import Foundation

final class LauncherAppDelegate: NSObject, NSApplicationDelegate {
    private let repoRoot: String
    private let port: Int
    private let openMode: String
    private let agentLabel: String
    private let plistPath: String
    private let logPath: String
    private var managedProcess: Process?
    private var launchInFlight = false

    override init() {
        let info = Bundle.main.infoDictionary ?? [:]
        let env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        self.repoRoot = env["LEDMAP_REPO_ROOT"] ?? (info["LEDMapRepoRoot"] as? String) ?? ""
        self.port = Int(env["LEDMAP_PORT"] ?? "") ?? (info["LEDMapPort"] as? Int) ?? 8780
        self.openMode = (env["LEDMAP_OPEN_MODE"] ?? (info["LEDMapOpenMode"] as? String) ?? "app").lowercased()
        self.agentLabel = (info["LEDMapLaunchAgentLabel"] as? String) ?? "co.dotfun.led-mapping-studio"
        self.plistPath = "\(home)/Library/LaunchAgents/\(self.agentLabel).plist"
        self.logPath = "\(home)/Library/Logs/led-mapping-studio.log"
        super.init()
    }

    private var studioURLString: String {
        "http://127.0.0.1:\(port)"
    }

    private var statusURL: URL {
        URL(string: "http://127.0.0.1:\(port)/api/status")!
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

        let openItem = NSMenuItem(title: "Open Studio Web App", action: #selector(menuOpenStudio), keyEquivalent: "")
        openItem.target = self
        menu.addItem(openItem)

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
        if launchInFlight { return }
        launchInFlight = true
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            defer {
                DispatchQueue.main.async { self.launchInFlight = false }
            }
            if !self.isServerHealthy() {
                self.startServerSync()
                if !self.waitForServerReady(timeoutSec: 25.0) {
                    DispatchQueue.main.async {
                        self.showStartupFailureAlert(message: "LED Mapping Studio server failed to start on 127.0.0.1:\(self.port).")
                    }
                    return
                }
            }
            DispatchQueue.main.async {
                self.openWebApp()
            }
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

    private func openWebApp() {
        let chromeApp = "/Applications/Google Chrome.app"
        let chromeBin = "\(chromeApp)/Contents/MacOS/Google Chrome"
        if openMode == "app", FileManager.default.isExecutableFile(atPath: chromeBin) {
            // Focus existing Chrome app window for 127.0.0.1:<port> if already open
            if focusExistingChromeAppWindow() {
                return
            }
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: chromeBin)
            proc.arguments = ["--app=\(studioURLString)"]
            proc.standardOutput = FileHandle.nullDevice
            proc.standardError = FileHandle.nullDevice
            do {
                try proc.run()
                return
            } catch {
                // Fall through to default browser
            }
        }
        if let url = URL(string: studioURLString) {
            NSWorkspace.shared.open(url)
        }
    }

    private func focusExistingChromeAppWindow() -> Bool {
        let script = """
        tell application "System Events"
          if not (exists process "Google Chrome") then return "no"
        end tell
        tell application "Google Chrome"
          repeat with w in windows
            try
              repeat with t in tabs of w
                if (URL of t) starts with "\(studioURLString)" then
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
