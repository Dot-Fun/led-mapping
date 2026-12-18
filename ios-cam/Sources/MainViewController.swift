import UIKit
import AVFoundation
import AudioToolbox

final class MainViewController: UIViewController {
    private let previewContainer = UIView()
    private let overlay = UIView()
    private var previewLayer: AVCaptureVideoPreviewLayer?

    private let lblEndpoint = UILabel()
    private let lblStatus = UILabel()
    private let lblRemote = UILabel()
    private let lblPaint = UILabel()

    private let btnTouch = UIButton(type: .system)
    private let btnScan = UIButton(type: .system)
    private let btnHeatmap = UIButton(type: .system)
    private let btnUndo = UIButton(type: .system)
    private let btnFx = UIButton(type: .system)
    private let btnLedPreset = UIButton(type: .system)
    private let btnAuto = UIButton(type: .system)
    private let btnDim = UIButton(type: .system)
    private let btnLink = UIButton(type: .system)

    private var cameraController: CameraController?
    private var httpServer: CameraHttpServer?
    private var beacon: DiscoveryBeacon?
    private var fieldActive = false

    private let preferredHttpPort: UInt16 = 8788
    private var activeHttpPort: UInt16 = 8788
    private var studioHostUrl: String?
    private var studioBusy = false
    private var studioScanning = false
    private var localBusy = false
    private var lastWorkSeq: Int?
    private var lastCompletionSeq: Int?
    private var statusPollTask: Task<Void, Never>?
    private var audioPlayer: AVAudioPlayer?
    private var dimmed = false
    private var paintHolding = false
    private var uiRotationDeg = 0
    private var savedBrightness: CGFloat = UIScreen.main.brightness

    private let haptic = UIImpactFeedbackGenerator(style: .light)
    private let notifyHaptic = UINotificationFeedbackGenerator()

    private lazy var modelCode: String = {
        let hw = NetworkUtils.hardwareModelCode()
        return hw.isEmpty ? UIDevice.current.model : hw
    }()

    private lazy var deviceId: String = {
        let vendorHex = (UIDevice.current.identifierForVendor?.uuidString ?? UUID().uuidString)
            .replacingOccurrences(of: "-", with: "")
            .prefix(6)
            .lowercased()
        let cleanModel = modelCode
            .replacingOccurrences(of: ",", with: "-")
            .replacingOccurrences(of: " ", with: "_")
        return "ios:\(cleanModel)-\(vendorHex)"
    }()

    override var preferredStatusBarStyle: UIStatusBarStyle { .lightContent }
    override var supportedInterfaceOrientations: UIInterfaceOrientationMask { .portrait }

    override func viewDidLoad() {
        super.viewDidLoad()
        haptic.prepare()
        buildUI()
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        previewLayer?.frame = previewContainer.bounds
        layoutOverlay()
    }

    override func viewSafeAreaInsetsDidChange() {
        super.viewSafeAreaInsetsDidChange()
        layoutOverlay()
    }

    // The app stays portrait-locked for the camera pipeline. Only the controls overlay turns upright.
    private func layoutOverlay() {
        let size = view.bounds.size
        let swap = uiRotationDeg % 180 != 0
        overlay.bounds = CGRect(x: 0, y: 0, width: swap ? size.height : size.width, height: swap ? size.width : size.height)
        overlay.center = CGPoint(x: size.width / 2, y: size.height / 2)
        overlay.transform = CGAffineTransform(rotationAngle: -CGFloat(uiRotationDeg) * .pi / 180)
        // Overlay edge i (clockwise from top) lies on screen edge i - k, so the notch stays clear at every angle.
        let s = view.safeAreaInsets
        let screen = [s.top, s.right, s.bottom, s.left]
        let k = uiRotationDeg / 90
        let m = (0..<4).map { screen[($0 - k + 4) % 4] }
        overlay.layoutMargins = UIEdgeInsets(top: m[0], left: m[3], bottom: m[2], right: m[1])
    }

    deinit {
        statusPollTask?.cancel()
        restoreBrightnessIfDimmed()
        beacon?.stop()
        httpServer?.stop()
        cameraController?.stop()
    }

    // MARK: - UI Layout (matching dotfun Android companion)

    private func buildUI() {
        view.backgroundColor = UIColor(hex: 0x100F0F)

        previewContainer.backgroundColor = UIColor(hex: 0x100F0F)
        previewContainer.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(previewContainer)

        // Frame-based container for the HUD and dock. layoutOverlay() sizes, rotates and insets it.
        overlay.insetsLayoutMarginsFromSafeArea = false
        view.addSubview(overlay)
        let margins = overlay.layoutMarginsGuide

        // Top HUD Overlay
        let topBar = UIView()
        topBar.backgroundColor = UIColor(hex: 0x100F0F, alpha: 0.80)
        topBar.translatesAutoresizingMaskIntoConstraints = false
        overlay.addSubview(topBar)

        let brandStack = UIStackView()
        brandStack.axis = .horizontal
        brandStack.alignment = .firstBaseline
        brandStack.spacing = 0
        brandStack.translatesAutoresizingMaskIntoConstraints = false

        let lblDot = UILabel()
        lblDot.text = "dot"
        lblDot.textColor = UIColor(hex: 0xFFFBED)
        lblDot.font = .systemFont(ofSize: 20, weight: .bold)

        let lblFun = UILabel()
        lblFun.text = "fun"
        lblFun.textColor = UIColor(hex: 0xFF3C00)
        lblFun.font = .systemFont(ofSize: 20, weight: .bold)

        let lblTitle = UILabel()
        lblTitle.text = "  Field controls"
        lblTitle.textColor = UIColor(hex: 0xE9CF77)
        lblTitle.font = .systemFont(ofSize: 12, weight: .bold)
        lblTitle.adjustsFontSizeToFitWidth = true

        styleButton(btnTouch, title: "Touch workspace ↗", bg: 0x322924, fg: 0xFFFBED, bold: true, fontSize: 12)
        btnTouch.heightAnchor.constraint(equalToConstant: 44).isActive = true
        btnTouch.accessibilityHint = "Opens Studio in your browser and pauses this camera until you return."
        btnTouch.addTarget(self, action: #selector(onTapTouch), for: .touchUpInside)

        brandStack.addArrangedSubview(lblDot)
        brandStack.addArrangedSubview(lblFun)
        brandStack.addArrangedSubview(lblTitle)
        brandStack.addArrangedSubview(UIView()) // spacer
        brandStack.addArrangedSubview(btnTouch)

        lblEndpoint.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        lblEndpoint.textColor = UIColor(hex: 0xE9CF77)
        lblEndpoint.text = "Starting HTTP server..."
        lblEndpoint.numberOfLines = 1
        lblEndpoint.adjustsFontSizeToFitWidth = true
        lblEndpoint.minimumScaleFactor = 0.75

        lblStatus.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        lblStatus.textColor = UIColor(hex: 0xA69C95)
        lblStatus.text = "Camera initializing..."
        lblStatus.numberOfLines = 1
        lblStatus.adjustsFontSizeToFitWidth = true
        lblStatus.minimumScaleFactor = 0.75

        lblRemote.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        lblRemote.textColor = UIColor(hex: 0x4ADE80)
        lblRemote.text = "Studio: waiting for link..."
        lblRemote.numberOfLines = 2

        let topStack = UIStackView(arrangedSubviews: [brandStack, lblEndpoint, lblStatus, lblRemote])
        topStack.axis = .vertical
        topStack.spacing = 4
        topStack.translatesAutoresizingMaskIntoConstraints = false
        topBar.addSubview(topStack)

        // Bottom Control Dock
        let bottomDock = UIView()
        bottomDock.backgroundColor = UIColor(hex: 0x100F0F, alpha: 0.88)
        bottomDock.translatesAutoresizingMaskIntoConstraints = false
        overlay.addSubview(bottomDock)

        styleButton(btnScan, title: "Scan round", bg: 0xFF3C00, fg: 0xFFFBED, bold: true, fontSize: 13)
        styleButton(btnHeatmap, title: "Paint", bg: 0x26211E, fg: 0xFFFBED, bold: false, fontSize: 13)
        styleButton(btnUndo, title: "↩", bg: 0x26211E, fg: 0xFFFBED, bold: true, fontSize: 16)
        styleButton(btnFx, title: "▶ FX", bg: 0x26211E, fg: 0xE9CF77, bold: true, fontSize: 13)
        btnUndo.accessibilityLabel = "Undo last round"
        btnFx.accessibilityLabel = "Toggle effects"

        styleButton(btnLedPreset, title: "LED Lock", bg: 0x1E1A18, fg: 0xDFD6CC, bold: false, fontSize: 12)
        styleButton(btnAuto, title: "Auto AE", bg: 0x1E1A18, fg: 0xDFD6CC, bold: false, fontSize: 12)
        styleButton(btnDim, title: "Dim", bg: 0x1E1A18, fg: 0xDFD6CC, bold: false, fontSize: 12)
        styleButton(btnLink, title: "Studio", bg: 0x1E1A18, fg: 0xE9CF77, bold: false, fontSize: 12)

        btnScan.addTarget(self, action: #selector(onTapScan), for: .touchUpInside)
        btnHeatmap.addTarget(self, action: #selector(onTapHeatmap), for: .touchUpInside)
        btnUndo.addTarget(self, action: #selector(onTapUndo), for: .touchUpInside)
        btnFx.addTarget(self, action: #selector(onTapFx), for: .touchUpInside)
        btnLedPreset.addTarget(self, action: #selector(onTapLedPreset), for: .touchUpInside)
        btnAuto.addTarget(self, action: #selector(onTapAuto), for: .touchUpInside)
        btnDim.addTarget(self, action: #selector(onTapDim), for: .touchUpInside)
        btnLink.addTarget(self, action: #selector(onTapLink), for: .touchUpInside)

        let row1 = UIStackView(arrangedSubviews: [btnScan, btnHeatmap, btnUndo, btnFx])
        row1.axis = .horizontal
        row1.spacing = 6
        row1.distribution = .fill
        row1.translatesAutoresizingMaskIntoConstraints = false

        let row2 = UIStackView(arrangedSubviews: [btnLedPreset, btnAuto, btnDim, btnLink])
        row2.axis = .horizontal
        row2.spacing = 6
        row2.distribution = .fillEqually
        row2.translatesAutoresizingMaskIntoConstraints = false

        lblPaint.text = "Measured off  ·  Blue interpolated  ·  Red unmapped"
        lblPaint.font = .systemFont(ofSize: 12, weight: .medium)
        lblPaint.textColor = UIColor(hex: 0xFFFBED)
        lblPaint.textAlignment = .center
        lblPaint.numberOfLines = 0
        lblPaint.isHidden = true
        let dockStack = UIStackView(arrangedSubviews: [lblPaint, row1, row2])
        dockStack.axis = .vertical
        dockStack.spacing = 6
        dockStack.translatesAutoresizingMaskIntoConstraints = false
        bottomDock.addSubview(dockStack)

        NSLayoutConstraint.activate([
            previewContainer.topAnchor.constraint(equalTo: view.topAnchor),
            previewContainer.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            previewContainer.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            previewContainer.bottomAnchor.constraint(equalTo: view.bottomAnchor),

            topBar.topAnchor.constraint(equalTo: overlay.topAnchor),
            topBar.leadingAnchor.constraint(equalTo: overlay.leadingAnchor),
            topBar.trailingAnchor.constraint(equalTo: overlay.trailingAnchor),

            topStack.topAnchor.constraint(equalTo: margins.topAnchor, constant: 10),
            topStack.leadingAnchor.constraint(equalTo: margins.leadingAnchor, constant: 14),
            topStack.trailingAnchor.constraint(equalTo: margins.trailingAnchor, constant: -14),
            topStack.bottomAnchor.constraint(equalTo: topBar.bottomAnchor, constant: -12),

            bottomDock.leadingAnchor.constraint(equalTo: overlay.leadingAnchor),
            bottomDock.trailingAnchor.constraint(equalTo: overlay.trailingAnchor),
            bottomDock.bottomAnchor.constraint(equalTo: overlay.bottomAnchor),

            dockStack.topAnchor.constraint(equalTo: bottomDock.topAnchor, constant: 10),
            dockStack.leadingAnchor.constraint(equalTo: margins.leadingAnchor, constant: 10),
            dockStack.trailingAnchor.constraint(equalTo: margins.trailingAnchor, constant: -10),
            dockStack.bottomAnchor.constraint(equalTo: margins.bottomAnchor, constant: -10),

            row1.heightAnchor.constraint(equalToConstant: 50),
            row2.heightAnchor.constraint(equalToConstant: 40),

            btnScan.widthAnchor.constraint(equalTo: btnHeatmap.widthAnchor, multiplier: 1.5),
            btnUndo.widthAnchor.constraint(equalTo: btnHeatmap.widthAnchor, multiplier: 0.8),
            btnFx.widthAnchor.constraint(equalTo: btnHeatmap.widthAnchor, multiplier: 0.9)
        ])
    }

    private func styleButton(_ btn: UIButton, title: String, bg: UInt32, fg: UInt32, bold: Bool, fontSize: CGFloat) {
        btn.setTitle(title, for: .normal)
        btn.setTitleColor(UIColor(hex: fg), for: .normal)
        btn.backgroundColor = UIColor(hex: bg)
        btn.titleLabel?.font = .systemFont(ofSize: fontSize, weight: bold ? .bold : .semibold)
        btn.titleLabel?.adjustsFontSizeToFitWidth = true
        btn.titleLabel?.minimumScaleFactor = 0.75
        btn.layer.cornerRadius = 10
        btn.contentEdgeInsets = UIEdgeInsets(top: 0, left: 6, bottom: 0, right: 6)
    }

    // MARK: - Camera & Services Lifecycle

    func resumeField() {
        guard !fieldActive else { return }
        fieldActive = true
        UIApplication.shared.isIdleTimerDisabled = true
        UIDevice.current.isBatteryMonitoringEnabled = true
        requestCameraAndStart()
        if let host = studioHostUrl { startStatusPolling(host: host) }
    }

    func suspendField() {
        guard fieldActive else { return }
        fieldActive = false
        statusPollTask?.cancel()
        statusPollTask = nil
        restoreBrightnessIfDimmed()
        audioPlayer?.stop()
        beacon?.stop()
        beacon = nil
        httpServer?.stop()
        httpServer = nil
        cameraController?.stop()
        UIDevice.current.isBatteryMonitoringEnabled = false
        UIApplication.shared.isIdleTimerDisabled = false
    }

    private func requestCameraAndStart() {
        #if targetEnvironment(simulator)
        startServices()
        return
        #else
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startServices()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    if granted {
                        self?.startServices()
                    } else {
                        self?.lblStatus.text = "Camera permission required! Enable in Settings."
                    }
                }
            }
        default:
            lblStatus.text = "Camera permission denied — enable in iOS Settings."
        }
        #endif
    }

    private func startServices() {
        guard fieldActive, httpServer == nil else { return }
        let controller = cameraController ?? CameraController { [weak self] msg in
            self?.lblStatus.text = msg
        }
        self.cameraController = controller
        controller.onOrientationChange = { [weak self] deg in
            self?.uiRotationDeg = deg
            self?.layoutOverlay()
        }

        if previewLayer == nil {
            let pLayer = AVCaptureVideoPreviewLayer(session: controller.session)
            pLayer.videoGravity = .resizeAspect
            pLayer.frame = previewContainer.bounds
            previewContainer.layer.addSublayer(pLayer)
            self.previewLayer = pLayer
        }

        controller.start()

        let sanitized = modelCode
            .replacingOccurrences(of: "[^A-Za-z0-9-]", with: "", options: .regularExpression)
            .prefix(16)
        let serviceName = "ledcam-\(sanitized)"

        let server = CameraHttpServer(
            preferredPort: preferredHttpPort,
            serviceName: serviceName,
            controller: controller,
            infoProvider: { [weak self] in
                guard let self = self else { return [:] }
                return controller.buildInfoDict(
                    deviceId: self.deviceId,
                    deviceName: self.displayName(),
                    modelCode: self.modelCode,
                    ip: NetworkUtils.localIPv4(),
                    port: self.activeHttpPort,
                    batteryPct: self.batteryPct()
                )
            },
            onHostDiscovered: { [weak self] hostUrl in
                DispatchQueue.main.async {
                    guard let self = self, self.fieldActive else { return }
                    if self.studioHostUrl != hostUrl {
                        self.studioHostUrl = hostUrl
                        self.lblRemote.textColor = UIColor(hex: 0x4ADE80)
                        self.lblRemote.text = "Connected to Studio: \(hostUrl)"
                        self.startStatusPolling(host: hostUrl)
                    }
                }
            },
            onPortBound: { [weak self] port in
                DispatchQueue.main.async {
                    guard let self = self else { return }
                    self.activeHttpPort = port
                    let ip = NetworkUtils.localIPv4()
                    self.lblEndpoint.text = "http://\(ip):\(port)  (\(self.deviceId))"
                }
            }
        )
        self.httpServer = server
        server.start()

        let disc = DiscoveryBeacon(udpBeaconPort: 8089) { [weak self] in
            guard let self = self else { return [:] }
            return [
                "type": "ledcam_beacon",
                "id": self.deviceId,
                "name": self.displayName(),
                "model": self.modelCode,
                "platform": "ios",
                "ip": NetworkUtils.localIPv4(),
                "port": Int(self.activeHttpPort),
                "hardware_level": controller.hardwareLevelName,
                "battery": self.batteryPct(),
                "os_version": UIDevice.current.systemVersion
            ]
        }
        self.beacon = disc
        disc.start()

        let ip = NetworkUtils.localIPv4()
        lblEndpoint.text = "http://\(ip):\(activeHttpPort)  (\(deviceId))"
    }

    private func displayName() -> String {
        let name = UIDevice.current.name.trimmingCharacters(in: .whitespacesAndNewlines)
        return name.isEmpty ? "iPhone (\(modelCode))" : name
    }

    private func batteryPct() -> Int {
        let lvl = UIDevice.current.batteryLevel
        return lvl >= 0 ? Int((lvl * 100.0).rounded()) : -1
    }

    // MARK: - Busy State & Completion Chime

    @MainActor
    private func updateUiBusyState() {
        let locked = studioBusy || studioScanning || localBusy
        let btns = [btnScan, btnHeatmap, btnUndo, btnFx, btnLedPreset, btnAuto, btnLink, btnTouch]
        for b in btns {
            b.isEnabled = !locked
            b.alpha = locked ? 0.35 : 1.0
        }
        // While a scan runs, the scan button stays live and cancels it.
        if studioScanning {
            btnScan.isEnabled = true
            btnScan.alpha = 1.0
        }
        btnScan.setTitle(studioScanning ? "Cancel scan" : "Scan round", for: .normal)
    }

    @MainActor
    private func playVoiceClip(_ name: String, fallbackSystemSound: SystemSoundID? = nil) {
        do {
            try AVAudioSession.sharedInstance().setCategory(.playback, options: [.mixWithOthers])
            try AVAudioSession.sharedInstance().setActive(true)
        } catch {}
        if let url = Bundle.main.url(forResource: name, withExtension: "mp3")
            ?? Bundle.main.url(forResource: name, withExtension: "mp3", subdirectory: "Sounds") {
            do {
                let player = try AVAudioPlayer(contentsOf: url)
                player.prepareToPlay()
                player.play()
                self.audioPlayer = player
                return
            } catch {}
        }
        if let sid = fallbackSystemSound {
            AudioServicesPlaySystemSound(sid)
        }
    }

    @MainActor
    private func playDoneChime(isError: Bool) {
        if isError {
            AudioServicesPlaySystemSound(1053)
        } else {
            playVoiceClip("scan_complete", fallbackSystemSound: 1025)
        }
        notifyHaptic.notificationOccurred(isError ? .error : .success)
    }

    private static func readStatus(host: String) async throws -> [String: Any] {
        guard let url = URL(string: "\(host)/api/status") else { throw URLError(.badURL) }
        let request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 2.5)
        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode),
              let status = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw URLError(.badServerResponse)
        }
        return status
    }

    private func startStatusPolling(host: String) {
        statusPollTask?.cancel()
        statusPollTask = Task { [weak self] in
            while !Task.isCancelled {
                if let status = try? await Self.readStatus(host: host), !Task.isCancelled {
                    self?.applyStudioStatus(status)
                }
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
    }

    @MainActor
    private func setPaintHolding(_ on: Bool) {
        paintHolding = on
        btnHeatmap.backgroundColor = UIColor(hex: on ? 0x15803D : 0x26211E)
        btnHeatmap.setTitle(on ? "Stop Paint" : "Paint", for: .normal)
        lblPaint.isHidden = !on
    }

    @MainActor
    private func applyStudioStatus(_ obj: [String: Any]) {
        let busy = (obj["busy"] as? Bool) ?? false
        let scanning = (obj["scanning"] as? Bool) ?? false
        let pct = (obj["pct"] as? Int) ?? 0
        let msg = (obj["message"] as? String) ?? ""
        let task = (obj["task"] as? String) ?? ""
        let workSeq = (obj["work_seq"] as? Int) ?? 0
        let seq = (obj["completion_seq"] as? Int) ?? 0
        let doneStatus = (obj["last_completion_status"] as? String) ?? "ok"
        let doneMsg = (obj["last_completion_message"] as? String) ?? ""

        studioBusy = busy
        studioScanning = scanning
        updateUiBusyState()
        setPaintHolding((obj["paint_holding"] as? Bool) ?? false)

        if let prevWork = lastWorkSeq {
            if workSeq > prevWork {
                lastWorkSeq = workSeq
                if busy && (scanning || task == "scan") {
                    playVoiceClip("scan_started")
                }
            }
        } else {
            lastWorkSeq = workSeq
        }

        if busy {
            let pctStr = pct > 0 ? " (\(pct)%)" : ""
            lblRemote.textColor = UIColor(hex: 0xFDE68A)
            if scanning || task == "scan" {
                let tail = !msg.isEmpty ? " · \(msg)" : ""
                lblRemote.text = "⚠ Scanning in progress — do not move cameras\(pctStr)\(tail)"
            } else {
                let label = !msg.isEmpty ? msg : (!task.isEmpty ? task : "Studio busy...")
                lblRemote.text = "⏳ Working\(pctStr): \(label)"
            }
        } else {
            if let prev = lastCompletionSeq {
                if seq > prev {
                    lastCompletionSeq = seq
                    let isErr = (doneStatus == "error")
                    lblRemote.textColor = UIColor(hex: isErr ? 0xF87171 : 0x4ADE80)
                    if !doneMsg.isEmpty {
                        lblRemote.text = (isErr ? "⚠ " : "✓ ") + doneMsg
                    }
                    playDoneChime(isError: isErr)
                }
            } else {
                lastCompletionSeq = seq
            }
        }
    }

    // MARK: - Button Actions

    @objc private func onTapTouch() {
        guard !studioBusy, !studioScanning, !localBusy else { return }
        guard let host = studioHostUrl, let url = URL(string: "\(host)/?touch=1") else {
            onTapLink()
            return
        }
        haptic.impactOccurred()
        localBusy = true
        updateUiBusyState()
        Task {
            // Another operator may have started a scan since the last poll.
            let status = try? await Self.readStatus(host: host)
            localBusy = false
            updateUiBusyState()
            guard fieldActive, studioHostUrl == host, !studioBusy, !studioScanning,
                  let scene = view.window?.windowScene, scene.activationState == .foregroundActive else { return }
            guard status?["busy"] as? Bool == false, status?["scanning"] as? Bool == false else {
                lblRemote.text = "Open Touch when Studio is connected and idle."
                return
            }
            suspendField()
            scene.open(url, options: nil) { [weak self] opened in
                guard !opened else { return }
                self?.resumeField()
                self?.lblRemote.text = "Could not open Studio in a browser."
            }
        }
    }

    @objc private func onTapScan() {
        if studioScanning {
            guard let host = studioHostUrl else { return }
            Task { _ = try? await postJson("\(host)/api/scan/cancel", body: [:]) }
            return
        }
        guard !studioBusy && !localBusy else { return }
        haptic.impactOccurred()
        guard let host = studioHostUrl else {
            lblRemote.text = "Not linked to Studio yet — tap Refresh Fleet or Studio"
            beacon?.broadcastNow()
            return
        }
        localBusy = true
        updateUiBusyState()
        lblRemote.textColor = UIColor(hex: 0xFDE68A)
        lblRemote.text = "⚡ Locking AE & scanning all cameras..."

        Task {
            do {
                _ = try await postJson("\(host)/api/cameras/lock-all", body: [:])
                let scanBody: [String: Any] = [
                    "mode": "ternary_ecc",
                    "brightness": 165,
                    "settle_ms": 140,
                    "paint_after_scan": true
                ]
                let resp = try await postJson("\(host)/api/scan/start", body: scanBody, timeoutSec: 240)
                let summary = (resp["summary_text"] as? String) ?? "Scan complete!"
                await MainActor.run {
                    if let holding = resp["paint_holding"] as? Bool { self.setPaintHolding(holding) }
                    self.lblRemote.textColor = UIColor(hex: 0x4ADE80)
                    self.lblRemote.text = "✓ \(summary)"
                    self.localBusy = false
                    self.updateUiBusyState()
                }
            } catch {
                await MainActor.run {
                    self.lblRemote.textColor = UIColor(hex: 0xF87171)
                    self.lblRemote.text = "Scan error: \(error.localizedDescription)"
                    self.localBusy = false
                    self.updateUiBusyState()
                }
            }
        }
    }

    @objc private func onTapHeatmap() {
        haptic.impactOccurred()
        triggerRemoteAction(paintHolding ? "/api/map/paint-coverage/stop" : "/api/map/paint-coverage",
                            fallback: paintHolding ? "Paint stopped" : "Paint on")
    }

    @objc private func onTapUndo() {
        haptic.impactOccurred()
        triggerRemoteAction("/api/rounds/undo-last", fallback: "Undid last round")
    }

    @objc private func onTapFx() {
        haptic.impactOccurred()
        triggerRemoteAction("/api/effects/toggle", fallback: "Toggled 3D FX")
    }

    @objc private func onTapLedPreset() {
        haptic.impactOccurred()
        cameraController?.applyLedScanPreset()
    }

    @objc private func onTapAuto() {
        haptic.impactOccurred()
        cameraController?.applyAutoPreset()
    }

    @objc private func onTapDim() {
        haptic.impactOccurred()
        dimmed.toggle()
        if dimmed {
            savedBrightness = UIScreen.main.brightness
            UIScreen.main.brightness = 0.02
            btnDim.setTitle("Bright", for: .normal)
        } else {
            UIScreen.main.brightness = savedBrightness
            btnDim.setTitle("Dim", for: .normal)
        }
    }

    func restoreBrightnessIfDimmed() {
        if dimmed {
            UIScreen.main.brightness = savedBrightness
            dimmed = false
            btnDim.setTitle("Dim", for: .normal)
        }
    }

    @objc private func onTapLink() {
        haptic.impactOccurred()
        beacon?.broadcastNow()
        let alert = UIAlertController(
            title: "Link to Studio",
            message: "Auto-discovery broadcasts on LAN. Enter Studio URL manually for Tailscale/cross-subnet:",
            preferredStyle: .alert
        )
        alert.addTextField { tf in
            tf.placeholder = "http://192.168.0.10:8780"
            tf.text = self.studioHostUrl ?? ""
            tf.keyboardType = .URL
            tf.autocapitalizationType = .none
            tf.autocorrectionType = .no
        }
        alert.addAction(UIAlertAction(title: "Cancel", style: .cancel))
        alert.addAction(UIAlertAction(title: "Connect", style: .default) { [weak self] _ in
            guard let self = self,
                  let raw = alert.textFields?.first?.text?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !raw.isEmpty else { return }
            let candidate = raw.contains("://") ? raw : "http://\(raw)"
            guard let normalized = CameraHttpServer.normalizeStudioHostUrl(candidate) else {
                self.lblRemote.textColor = UIColor(hex: 0xF87171)
                self.lblRemote.text = "Invalid Studio URL (use https:// or a private LAN/Tailnet IP)"
                return
            }
            self.studioHostUrl = normalized
            self.startStatusPolling(host: normalized)
            self.lblRemote.text = "Registering with \(normalized)..."
            let myUrl = "http://\(NetworkUtils.localIPv4()):\(self.activeHttpPort)"
            Task {
                do {
                    _ = try await self.postJson("\(normalized)/api/cameras/add", body: ["base_url": myUrl], timeoutSec: 8)
                    await MainActor.run {
                        self.lblRemote.text = "Connected to Studio: \(normalized)"
                    }
                } catch {
                    await MainActor.run {
                        self.lblRemote.text = "Linked URL set (register err: \(error.localizedDescription))"
                    }
                }
            }
        })
        present(alert, animated: true)
    }

    private func triggerRemoteAction(_ path: String, fallback: String) {
        guard !studioBusy && !localBusy else { return }
        guard let host = studioHostUrl else {
            lblRemote.text = "Not linked to Studio yet"
            beacon?.broadcastNow()
            return
        }
        localBusy = true
        updateUiBusyState()
        lblRemote.textColor = UIColor(hex: 0xFDE68A)
        lblRemote.text = "Working (\(path))..."
        Task {
            do {
                let resp = try await postJson("\(host)\(path)", body: [:], timeoutSec: 120)
                let msg = (resp["summary_text"] as? String) ?? fallback
                await MainActor.run {
                    if let holding = resp["holding"] as? Bool { self.setPaintHolding(holding) }
                    self.lblRemote.textColor = UIColor(hex: 0x4ADE80)
                    self.lblRemote.text = "✓ \(msg)"
                    self.localBusy = false
                    self.updateUiBusyState()
                }
            } catch {
                await MainActor.run {
                    self.lblRemote.textColor = UIColor(hex: 0xF87171)
                    self.lblRemote.text = "Error: \(error.localizedDescription)"
                    self.localBusy = false
                    self.updateUiBusyState()
                }
            }
        }
    }

    private func postJson(_ urlStr: String, body: [String: Any], timeoutSec: TimeInterval = 10) async throws -> [String: Any] {
        guard let url = URL(string: urlStr) else {
            throw NSError(domain: "LEDMapCam", code: -1, userInfo: [NSLocalizedDescriptionKey: "Invalid URL: \(urlStr)"])
        }
        var req = URLRequest(url: url, timeoutInterval: timeoutSec)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: body, options: [])

        let (data, response) = try await URLSession.shared.data(for: req)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        let parsed = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        guard (200...299).contains(code) else {
            let detail = (parsed["detail"] as? String) ?? String(data: data, encoding: .utf8) ?? "HTTP \(code)"
            throw NSError(domain: "LEDMapCam", code: code, userInfo: [NSLocalizedDescriptionKey: "HTTP \(code): \(detail)"])
        }
        return parsed
    }
}

private extension UIColor {
    convenience init(hex: UInt32, alpha: CGFloat = 1.0) {
        let r = CGFloat((hex >> 16) & 0xFF) / 255.0
        let g = CGFloat((hex >> 8) & 0xFF) / 255.0
        let b = CGFloat(hex & 0xFF) / 255.0
        self.init(red: r, green: g, blue: b, alpha: alpha)
    }
}
