import Foundation
import AVFoundation
import AppKit
import ImageIO
import QuartzCore

// MARK: - GUI Session Check

func hasActiveWindowServerSession() -> Bool {
    return CGSessionCopyCurrentDictionary() != nil
}

// MARK: - View Mode & Camera Metadata

enum CameraViewMode {
    case localHub(hub: CameraHub, port: UInt16, initialDevice: String?)
    case remoteViewer(baseURL: URL, initialDevice: String?)
}

struct CameraDeviceEntry: Equatable {
    let uniqueId: String
    let name: String
    let width: Int
    let height: Int
    let configLockedByOtherApp: Bool
}

// MARK: - Framing Overlay (exact FOV border + rule of thirds + center crosshair)

final class FramingOverlayView: NSView {
    var videoRect: NSRect = .zero {
        didSet {
            if videoRect != oldValue {
                needsDisplay = true
            }
        }
    }
    var showGrid: Bool = true {
        didSet { needsDisplay = true }
    }

    override var isOpaque: Bool { false }

    override func hitTest(_ point: NSPoint) -> NSView? {
        return nil
    }

    override func draw(_ dirtyRect: NSRect) {
        guard videoRect.width > 8, videoRect.height > 8 else { return }
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }

        ctx.saveGState()
        // Subtle 1px frame outline marking the exact camera sensor FOV edge
        ctx.setStrokeColor(NSColor(white: 1.0, alpha: 0.22).cgColor)
        ctx.setLineWidth(1.0)
        ctx.stroke(videoRect.insetBy(dx: 0.5, dy: 0.5))

        if showGrid {
            // Rule of thirds lines
            ctx.setStrokeColor(NSColor(white: 1.0, alpha: 0.16).cgColor)
            ctx.setLineWidth(1.0)
            for i in 1...2 {
                let frac = CGFloat(i) / 3.0
                let x = videoRect.minX + videoRect.width * frac
                ctx.move(to: CGPoint(x: x, y: videoRect.minY))
                ctx.addLine(to: CGPoint(x: x, y: videoRect.maxY))

                let y = videoRect.minY + videoRect.height * frac
                ctx.move(to: CGPoint(x: videoRect.minX, y: y))
                ctx.addLine(to: CGPoint(x: videoRect.maxX, y: y))
            }
            ctx.strokePath()

            // Center aiming crosshair (dotfun orange accent)
            let cx = videoRect.midX
            let cy = videoRect.midY
            let arm: CGFloat = min(18.0, min(videoRect.width, videoRect.height) * 0.04)
            let gap: CGFloat = 4.0

            ctx.setStrokeColor(NSColor(srgbRed: 1.0, green: 0.31, blue: 0.09, alpha: 0.85).cgColor)
            ctx.setLineWidth(1.5)

            ctx.move(to: CGPoint(x: cx - arm, y: cy))
            ctx.addLine(to: CGPoint(x: cx - gap, y: cy))
            ctx.move(to: CGPoint(x: cx + gap, y: cy))
            ctx.addLine(to: CGPoint(x: cx + arm, y: cy))
            ctx.move(to: CGPoint(x: cx, y: cy - arm))
            ctx.addLine(to: CGPoint(x: cx, y: cy - gap))
            ctx.move(to: CGPoint(x: cx, y: cy + gap))
            ctx.addLine(to: CGPoint(x: cx, y: cy + arm))
            ctx.strokePath()

            let circleRect = CGRect(x: cx - gap, y: cy - gap, width: gap * 2, height: gap * 2)
            ctx.setStrokeColor(NSColor(srgbRed: 1.0, green: 0.31, blue: 0.09, alpha: 0.65).cgColor)
            ctx.setLineWidth(1.0)
            ctx.strokeEllipse(in: circleRect)
        }
        ctx.restoreGState()
    }
}

// MARK: - Video Canvas View (supports both AVCaptureVideoPreviewLayer and MJPEG CGImage)

final class CameraCanvasView: NSView {
    private let videoHostLayer = CALayer()
    private let mjpegLayer = CALayer()
    private var previewLayer: AVCaptureVideoPreviewLayer?
    private let overlayView = FramingOverlayView()
    private let statusLabel = NSTextField(labelWithString: "Connecting to camera...")

    private var videoSize = CGSize(width: 16, height: 9)

    var showGrid: Bool = true {
        didSet { overlayView.showGrid = showGrid }
    }

    var mirrored: Bool = false {
        didSet { applyMirrorTransform() }
    }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor(srgbRed: 0.03, green: 0.03, blue: 0.04, alpha: 1.0).cgColor

        videoHostLayer.anchorPoint = CGPoint(x: 0.5, y: 0.5)
        videoHostLayer.backgroundColor = NSColor.clear.cgColor
        layer?.addSublayer(videoHostLayer)

        mjpegLayer.contentsGravity = .resizeAspect
        mjpegLayer.backgroundColor = NSColor.clear.cgColor
        mjpegLayer.isHidden = true
        videoHostLayer.addSublayer(mjpegLayer)

        overlayView.translatesAutoresizingMaskIntoConstraints = false
        addSubview(overlayView)
        NSLayoutConstraint.activate([
            overlayView.leadingAnchor.constraint(equalTo: leadingAnchor),
            overlayView.trailingAnchor.constraint(equalTo: trailingAnchor),
            overlayView.topAnchor.constraint(equalTo: topAnchor),
            overlayView.bottomAnchor.constraint(equalTo: bottomAnchor),
        ])

        statusLabel.font = NSFont.systemFont(ofSize: 14, weight: .medium)
        statusLabel.textColor = NSColor(white: 0.72, alpha: 1.0)
        statusLabel.alignment = .center
        statusLabel.translatesAutoresizingMaskIntoConstraints = false
        addSubview(statusLabel)
        NSLayoutConstraint.activate([
            statusLabel.centerXAnchor.constraint(equalTo: centerXAnchor),
            statusLabel.centerYAnchor.constraint(equalTo: centerYAnchor),
        ])
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        videoHostLayer.bounds = bounds
        videoHostLayer.position = CGPoint(x: bounds.midX, y: bounds.midY)
        mjpegLayer.frame = videoHostLayer.bounds
        previewLayer?.frame = videoHostLayer.bounds
        CATransaction.commit()
        updateOverlayRect()
    }

    func setStatusMessage(_ message: String?) {
        if let msg = message, !msg.isEmpty {
            statusLabel.stringValue = msg
            statusLabel.isHidden = false
        } else {
            statusLabel.isHidden = true
        }
    }

    func attachLocalSession(_ session: AVCaptureSession, width: Int, height: Int) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        mjpegLayer.isHidden = true
        mjpegLayer.contents = nil
        previewLayer?.removeFromSuperlayer()

        let layer = AVCaptureVideoPreviewLayer(session: session)
        layer.videoGravity = .resizeAspect
        layer.frame = videoHostLayer.bounds
        videoHostLayer.addSublayer(layer)
        previewLayer = layer
        CATransaction.commit()

        if width > 0 && height > 0 {
            videoSize = CGSize(width: width, height: height)
        }
        applyMirrorTransform()
        updateOverlayRect()
        setStatusMessage(nil)
    }

    func displayMJPEGImage(_ image: CGImage) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        previewLayer?.removeFromSuperlayer()
        previewLayer = nil
        mjpegLayer.isHidden = false
        mjpegLayer.contents = image
        CATransaction.commit()

        let newSize = CGSize(width: image.width, height: image.height)
        if newSize.width > 0, newSize.height > 0, newSize != videoSize {
            videoSize = newSize
            updateOverlayRect()
        }
        setStatusMessage(nil)
    }

    func clearFrame(message: String) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        mjpegLayer.contents = nil
        CATransaction.commit()
        setStatusMessage(message)
    }

    private func applyMirrorTransform() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        videoHostLayer.transform = mirrored ? CATransform3DMakeScale(-1.0, 1.0, 1.0) : CATransform3DIdentity
        CATransaction.commit()
    }

    private func updateOverlayRect() {
        guard bounds.width > 0, bounds.height > 0, videoSize.width > 0, videoSize.height > 0 else {
            overlayView.videoRect = .zero
            return
        }
        let viewAspect = bounds.width / bounds.height
        let vidAspect = videoSize.width / videoSize.height
        let fitted: NSRect
        if vidAspect > viewAspect {
            let h = bounds.width / vidAspect
            fitted = NSRect(x: 0, y: (bounds.height - h) * 0.5, width: bounds.width, height: h)
        } else {
            let w = bounds.height * vidAspect
            fitted = NSRect(x: (bounds.width - w) * 0.5, y: 0, width: w, height: bounds.height)
        }
        overlayView.videoRect = fitted
    }
}

// MARK: - MJPEG HTTP Stream Client (for --viewer mode)

final class MJPEGStreamClient: NSObject, URLSessionDataDelegate {
    private var session: URLSession?
    private var task: URLSessionDataTask?
    private var buffer = Data()
    private var isStopped = false
    private let decodeQueue = DispatchQueue(label: "mjpeg.decode", qos: .userInteractive)
    private let stateLock = NSLock()
    private var isDecodingFrame = false

    var onFrame: ((CGImage) -> Void)?
    var onDisconnect: ((String) -> Void)?

    func start(url: URL) {
        stop()
        isStopped = false
        buffer.removeAll(keepingCapacity: true)

        let config = URLSessionConfiguration.ephemeral
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.timeoutIntervalForRequest = 10
        config.timeoutIntervalForResource = TimeInterval(Int.max)
        let delegateQueue = OperationQueue()
        delegateQueue.maxConcurrentOperationCount = 1
        let s = URLSession(configuration: config, delegate: self, delegateQueue: delegateQueue)
        self.session = s

        var req = URLRequest(url: url)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        let t = s.dataTask(with: req)
        self.task = t
        t.resume()
    }

    func stop() {
        isStopped = true
        task?.cancel()
        task = nil
        session?.invalidateAndCancel()
        session = nil
        buffer.removeAll(keepingCapacity: false)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard !isStopped else { return }
        buffer.append(data)
        if buffer.count > 16 * 1024 * 1024 {
            buffer.removeAll(keepingCapacity: false)
            return
        }
        extractFrames()
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard !isStopped else { return }
        let msg = error?.localizedDescription ?? "Stream closed"
        DispatchQueue.main.async { [weak self] in
            self?.onDisconnect?(msg)
        }
    }

    private func extractFrames() {
        let headerSep = Data([0x0D, 0x0A, 0x0D, 0x0A]) // \r\n\r\n
        let boundaryPrefix = Data("--ledcamframe".utf8)
        var latestJPEG: Data?

        while true {
            guard let bRange = buffer.range(of: boundaryPrefix) else {
                // Keep small tail in case boundary spans chunks
                if buffer.count > 64 {
                    buffer.removeSubrange(0..<(buffer.count - 64))
                }
                break
            }
            if bRange.lowerBound > 0 {
                buffer.removeSubrange(0..<bRange.lowerBound)
            }
            guard let sepRange = buffer.range(of: headerSep) else {
                break
            }
            let headerData = buffer.subdata(in: 0..<sepRange.lowerBound)
            let bodyStart = sepRange.upperBound
            guard let headerStr = String(data: headerData, encoding: .utf8) else {
                buffer.removeSubrange(0..<bodyStart)
                continue
            }

            var contentLength: Int?
            for line in headerStr.components(separatedBy: "\r\n") {
                let lower = line.lowercased()
                if lower.hasPrefix("content-length:") {
                    let val = line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)
                    contentLength = Int(val)
                    break
                }
            }

            if let len = contentLength, len > 0 {
                let frameEnd = bodyStart + len
                if buffer.count < frameEnd {
                    break
                }
                latestJPEG = buffer.subdata(in: bodyStart..<frameEnd)
                buffer.removeSubrange(0..<frameEnd)
            } else {
                // Fallback: wait for next boundary
                if let nextRange = buffer.range(of: boundaryPrefix, options: [], in: bodyStart..<buffer.count) {
                    latestJPEG = buffer.subdata(in: bodyStart..<nextRange.lowerBound)
                    buffer.removeSubrange(0..<nextRange.lowerBound)
                } else {
                    break
                }
            }
        }

        guard let jpeg = latestJPEG else { return }

        // Drop stale frames if decode is still busy
        stateLock.lock()
        if isDecodingFrame {
            stateLock.unlock()
            return
        }
        isDecodingFrame = true
        stateLock.unlock()

        decodeQueue.async { [weak self] in
            defer {
                self?.stateLock.lock()
                self?.isDecodingFrame = false
                self?.stateLock.unlock()
            }
            guard let src = CGImageSourceCreateWithData(jpeg as CFData, nil),
                  let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
                return
            }
            DispatchQueue.main.async { [weak self] in
                guard let self = self, !self.isStopped else { return }
                self.onFrame?(cg)
            }
        }
    }
}

// MARK: - Main Viewfinder Window Controller

final class CameraViewWindowController: NSWindowController, NSWindowDelegate {
    private let mode: CameraViewMode
    private let canvasView = CameraCanvasView()
    private let statusDot = NSView()
    private let cameraPopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let refreshButton = NSButton(title: "↻", target: nil, action: nil)
    private let extLockBadge = NSTextField(labelWithString: "EXT LOCK")
    private let metaLabel = NSTextField(labelWithString: "")
    private let gridButton = NSButton(title: "Grid", target: nil, action: nil)
    private let mirrorButton = NSButton(title: "Mirror", target: nil, action: nil)
    private let pinButton = NSButton(title: "Pin", target: nil, action: nil)

    private var devices: [CameraDeviceEntry] = []
    private var selectedDeviceId: String?
    private var mjpegClient: MJPEGStreamClient?
    private var pollTimer: Timer?
    private var reconnectWorkItem: DispatchWorkItem?
    private var isPinned = false

    init(mode: CameraViewMode) {
        self.mode = mode
        let initialRect = NSRect(x: 0, y: 0, width: 960, height: 584)
        let style: NSWindow.StyleMask = [.titled, .closable, .miniaturizable, .resizable]
        let win = NSWindow(contentRect: initialRect, styleMask: style, backing: .buffered, defer: false)
        win.minSize = NSSize(width: 480, height: 314)
        win.backgroundColor = NSColor(srgbRed: 0.05, green: 0.05, blue: 0.06, alpha: 1.0)
        win.appearance = NSAppearance(named: .darkAqua)
        win.titlebarAppearsTransparent = false
        win.collectionBehavior = [.fullScreenPrimary]
        win.isReleasedWhenClosed = false
        win.center()

        super.init(window: win)
        win.delegate = self

        switch mode {
        case .localHub(_, let port, let initial):
            self.selectedDeviceId = initial
            let host = Host.current().localizedName ?? ProcessInfo.processInfo.hostName
            win.title = "LED Mapping Camera View — \(host) (:\(port))"
        case .remoteViewer(let baseURL, let initial):
            self.selectedDeviceId = initial
            let host = Host.current().localizedName ?? ProcessInfo.processInfo.hostName
            let portStr = baseURL.port.map { ":\($0)" } ?? ""
            win.title = "LED Mapping Camera View — \(host) (\(portStr.isEmpty ? baseURL.absoluteString : portStr))"
        }

        setupUI()
        refreshDevices(forceRestart: true)
        pollTimer = Timer.scheduledTimer(withTimeInterval: 3.5, repeats: true) { [weak self] _ in
            self?.refreshDevices(forceRestart: false)
        }
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    deinit {
        pollTimer?.invalidate()
        reconnectWorkItem?.cancel()
        mjpegClient?.stop()
    }

    private func setupUI() {
        guard let contentView = window?.contentView else { return }

        let topBar = NSView()
        topBar.wantsLayer = true
        topBar.layer?.backgroundColor = NSColor(srgbRed: 0.09, green: 0.09, blue: 0.11, alpha: 1.0).cgColor
        topBar.translatesAutoresizingMaskIntoConstraints = false

        let divider = NSView()
        divider.wantsLayer = true
        divider.layer?.backgroundColor = NSColor(white: 1.0, alpha: 0.12).cgColor
        divider.translatesAutoresizingMaskIntoConstraints = false

        statusDot.wantsLayer = true
        statusDot.layer?.cornerRadius = 4.5
        statusDot.layer?.backgroundColor = NSColor.systemOrange.cgColor
        statusDot.translatesAutoresizingMaskIntoConstraints = false

        cameraPopup.target = self
        cameraPopup.action = #selector(cameraSelectionChanged)
        cameraPopup.controlSize = .small
        cameraPopup.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        cameraPopup.translatesAutoresizingMaskIntoConstraints = false
        cameraPopup.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        refreshButton.bezelStyle = .rounded
        refreshButton.controlSize = .small
        refreshButton.target = self
        refreshButton.action = #selector(refreshClicked)
        refreshButton.toolTip = "Refresh cameras"
        refreshButton.translatesAutoresizingMaskIntoConstraints = false

        extLockBadge.font = NSFont.systemFont(ofSize: 10, weight: .bold)
        extLockBadge.textColor = NSColor.systemOrange
        extLockBadge.wantsLayer = true
        extLockBadge.layer?.backgroundColor = NSColor.systemOrange.withAlphaComponent(0.16).cgColor
        extLockBadge.layer?.cornerRadius = 4
        extLockBadge.isHidden = true
        extLockBadge.translatesAutoresizingMaskIntoConstraints = false

        metaLabel.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
        metaLabel.textColor = NSColor(white: 0.65, alpha: 1.0)
        metaLabel.translatesAutoresizingMaskIntoConstraints = false

        configureToggleButton(gridButton, action: #selector(toggleGrid), active: true)
        configureToggleButton(mirrorButton, action: #selector(toggleMirror), active: false)
        configureToggleButton(pinButton, action: #selector(togglePin), active: false)

        let leftStack = NSStackView(views: [statusDot, cameraPopup, refreshButton])
        leftStack.orientation = .horizontal
        leftStack.alignment = .centerY
        leftStack.spacing = 8
        leftStack.translatesAutoresizingMaskIntoConstraints = false

        let rightStack = NSStackView(views: [extLockBadge, metaLabel, gridButton, mirrorButton, pinButton])
        rightStack.orientation = .horizontal
        rightStack.alignment = .centerY
        rightStack.spacing = 6
        rightStack.translatesAutoresizingMaskIntoConstraints = false

        topBar.addSubview(leftStack)
        topBar.addSubview(rightStack)

        canvasView.translatesAutoresizingMaskIntoConstraints = false

        contentView.addSubview(topBar)
        contentView.addSubview(divider)
        contentView.addSubview(canvasView)

        NSLayoutConstraint.activate([
            topBar.topAnchor.constraint(equalTo: contentView.topAnchor),
            topBar.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
            topBar.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
            topBar.heightAnchor.constraint(equalToConstant: 44),

            statusDot.widthAnchor.constraint(equalToConstant: 9),
            statusDot.heightAnchor.constraint(equalToConstant: 9),
            cameraPopup.widthAnchor.constraint(greaterThanOrEqualToConstant: 160),
            cameraPopup.widthAnchor.constraint(lessThanOrEqualToConstant: 320),

            leftStack.leadingAnchor.constraint(equalTo: topBar.leadingAnchor, constant: 12),
            leftStack.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            rightStack.trailingAnchor.constraint(equalTo: topBar.trailingAnchor, constant: -12),
            rightStack.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            leftStack.trailingAnchor.constraint(lessThanOrEqualTo: rightStack.leadingAnchor, constant: -12),

            divider.topAnchor.constraint(equalTo: topBar.bottomAnchor),
            divider.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
            divider.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
            divider.heightAnchor.constraint(equalToConstant: 1),

            canvasView.topAnchor.constraint(equalTo: divider.bottomAnchor),
            canvasView.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
            canvasView.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
            canvasView.bottomAnchor.constraint(equalTo: contentView.bottomAnchor),
        ])
    }

    private func configureToggleButton(_ btn: NSButton, action: Selector, active: Bool) {
        btn.bezelStyle = .rounded
        btn.setButtonType(.pushOnPushOff)
        btn.controlSize = .small
        btn.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        btn.state = active ? .on : .off
        btn.target = self
        btn.action = action
        btn.translatesAutoresizingMaskIntoConstraints = false
    }

    private func setStatusColor(_ color: NSColor) {
        statusDot.layer?.backgroundColor = color.cgColor
    }

    // MARK: - Actions

    @objc func refreshClicked() {
        refreshDevices(forceRestart: true)
    }

    @objc func cameraSelectionChanged() {
        let idx = cameraPopup.indexOfSelectedItem
        guard idx >= 0, idx < devices.count else { return }
        selectedDeviceId = devices[idx].uniqueId
        activateSelectedCamera()
    }

    @objc func toggleGrid() {
        let on = !canvasView.showGrid
        canvasView.showGrid = on
        gridButton.state = on ? .on : .off
    }

    @objc func toggleMirror() {
        let on = !canvasView.mirrored
        canvasView.mirrored = on
        mirrorButton.state = on ? .on : .off
    }

    @objc func togglePin() {
        isPinned.toggle()
        pinButton.state = isPinned ? .on : .off
        window?.level = isPinned ? .floating : .normal
    }

    // MARK: - Device Discovery & Stream Activation

    private func refreshDevices(forceRestart: Bool) {
        switch mode {
        case .localHub(let hub, _, _):
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                let rawList = hub.listDevicesJSON()
                let parsed = Self.parseDevices(rawList)
                DispatchQueue.main.async {
                    self?.applyDeviceList(parsed, forceRestart: forceRestart)
                }
            }

        case .remoteViewer(let baseURL, _):
            let url = baseURL.appendingPathComponent("devices")
            var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 3.0)
            req.httpMethod = "GET"
            URLSession.shared.dataTask(with: req) { [weak self] data, _, err in
                guard let self = self else { return }
                guard err == nil,
                      let data = data,
                      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let rawList = obj["devices"] as? [[String: Any]] else {
                    DispatchQueue.main.async {
                        if self.devices.isEmpty {
                            self.setStatusColor(.systemOrange)
                            self.canvasView.setStatusMessage("Waiting for macos-cam at \(baseURL.absoluteString)...")
                        }
                    }
                    return
                }
                let parsed = Self.parseDevices(rawList)
                DispatchQueue.main.async {
                    self.applyDeviceList(parsed, forceRestart: forceRestart)
                }
            }.resume()
        }
    }

    private static func parseDevices(_ rawList: [[String: Any]]) -> [CameraDeviceEntry] {
        return rawList.compactMap { dict in
            guard let uid = dict["unique_id"] as? String else { return nil }
            let name = (dict["name"] as? String) ?? uid
            let w = (dict["width"] as? Int) ?? 0
            let h = (dict["height"] as? Int) ?? 0
            let locked = (dict["config_locked_by_other_app"] as? Bool) ?? false
            return CameraDeviceEntry(uniqueId: uid, name: name, width: w, height: h, configLockedByOtherApp: locked)
        }
    }

    private func applyDeviceList(_ newDevices: [CameraDeviceEntry], forceRestart: Bool) {
        let prevSelected = selectedDeviceId
        let listChanged = newDevices != devices
        devices = newDevices

        if listChanged {
            cameraPopup.removeAllItems()
            for d in devices {
                cameraPopup.addItem(withTitle: d.name)
            }
        }

        guard !devices.isEmpty else {
            selectedDeviceId = nil
            setStatusColor(.systemRed)
            metaLabel.stringValue = "No cameras"
            extLockBadge.isHidden = true
            canvasView.clearFrame(message: "No cameras detected")
            return
        }

        if let cur = selectedDeviceId,
           let idx = devices.firstIndex(where: { $0.uniqueId == cur || $0.name == cur }) {
            selectedDeviceId = devices[idx].uniqueId
            cameraPopup.selectItem(at: idx)
        } else {
            selectedDeviceId = devices[0].uniqueId
            cameraPopup.selectItem(at: 0)
        }

        updateMetaLabel(actualWidth: nil, actualHeight: nil)

        if forceRestart || prevSelected != selectedDeviceId {
            activateSelectedCamera()
        }
    }

    private func updateMetaLabel(actualWidth: Int?, actualHeight: Int?) {
        let entry = devices.first(where: { $0.uniqueId == selectedDeviceId })
        let w = actualWidth ?? entry?.width ?? 0
        let h = actualHeight ?? entry?.height ?? 0
        let endpointText: String
        switch mode {
        case .localHub(_, let port, _):
            endpointText = ":\(port)"
        case .remoteViewer(let baseURL, _):
            endpointText = baseURL.port.map { ":\($0)" } ?? baseURL.host ?? ""
        }
        if w > 0 && h > 0 {
            metaLabel.stringValue = "\(w)×\(h) · \(endpointText)"
        } else {
            metaLabel.stringValue = endpointText
        }
        extLockBadge.isHidden = !(entry?.configLockedByOtherApp ?? false)
    }

    private func activateSelectedCamera() {
        reconnectWorkItem?.cancel()
        reconnectWorkItem = nil
        guard let uid = selectedDeviceId else { return }

        switch mode {
        case .localHub(let hub, _, _):
            let auth = AVCaptureDevice.authorizationStatus(for: .video)
            if auth == .notDetermined {
                setStatusColor(.systemOrange)
                canvasView.setStatusMessage("Requesting macOS camera permission — click Allow...")
                AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                    DispatchQueue.main.async {
                        guard let self = self else { return }
                        if granted {
                            self.refreshDevices(forceRestart: true)
                        } else {
                            self.setStatusColor(.systemRed)
                            self.canvasView.clearFrame(message: "Camera permission denied — enable in System Settings → Privacy & Security → Camera")
                        }
                    }
                }
                return
            } else if auth == .denied || auth == .restricted {
                setStatusColor(.systemRed)
                canvasView.clearFrame(message: "Camera permission denied — enable in System Settings → Privacy & Security → Camera")
                return
            }

            setStatusColor(.systemOrange)
            canvasView.setStatusMessage("Opening camera...")
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                do {
                    let stream = try hub.getOrOpenStream(uniqueId: uid)
                    let info = stream.infoDict()
                    let w = (info["width"] as? Int) ?? 0
                    let h = (info["height"] as? Int) ?? 0
                    DispatchQueue.main.async {
                        guard let self = self, self.selectedDeviceId == uid else { return }
                        self.canvasView.attachLocalSession(stream.session, width: w, height: h)
                        self.setStatusColor(.systemGreen)
                        self.updateMetaLabel(actualWidth: w > 0 ? w : nil, actualHeight: h > 0 ? h : nil)
                    }
                } catch {
                    DispatchQueue.main.async {
                        guard let self = self else { return }
                        self.setStatusColor(.systemRed)
                        self.canvasView.clearFrame(message: "Failed to open camera: \(error.localizedDescription)")
                    }
                }
            }

        case .remoteViewer(let baseURL, _):
            mjpegClient?.stop()
            let client = MJPEGStreamClient()
            mjpegClient = client
            setStatusColor(.systemOrange)
            canvasView.setStatusMessage("Connecting to camera stream...")

            var comps = URLComponents(url: baseURL.appendingPathComponent("preview"), resolvingAgainstBaseURL: false)
            comps?.queryItems = [URLQueryItem(name: "device", value: uid)]
            guard let streamURL = comps?.url else { return }

            client.onFrame = { [weak self] cgImage in
                guard let self = self else { return }
                self.canvasView.displayMJPEGImage(cgImage)
                self.setStatusColor(.systemGreen)
                self.updateMetaLabel(actualWidth: cgImage.width, actualHeight: cgImage.height)
            }
            client.onDisconnect = { [weak self] _ in
                guard let self = self else { return }
                self.setStatusColor(.systemOrange)
                self.canvasView.setStatusMessage("Stream paused — reconnecting...")
                let item = DispatchWorkItem { [weak self] in
                    self?.activateSelectedCamera()
                }
                self.reconnectWorkItem = item
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.5, execute: item)
            }
            client.start(url: streamURL)
        }
    }
}

// MARK: - AppKit Application Delegate & Runner

final class CameraViewAppDelegate: NSObject, NSApplicationDelegate {
    private let mode: CameraViewMode
    private var controller: CameraViewWindowController?
    private var signalSources: [DispatchSourceSignal] = []

    init(mode: CameraViewMode) {
        self.mode = mode
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        installSignalHandlers()
        setupMainMenu()

        let wc = CameraViewWindowController(mode: mode)
        self.controller = wc
        wc.showWindow(nil)
        wc.window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        switch mode {
        case .remoteViewer:
            // Viewer is a separate window process; closing it exits the viewer without touching the background server.
            return true
        case .localHub:
            // Keep serving Studio HTTP endpoints even if the user closes the preview window; Dock click reopens it.
            return false
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            controller?.showWindow(nil)
            controller?.window?.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
        }
        return true
    }

    private func installSignalHandlers() {
        for sig in [SIGINT, SIGTERM] {
            signal(sig, SIG_IGN)
            let src = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            src.setEventHandler {
                NSApp.terminate(nil)
            }
            src.resume()
            signalSources.append(src)
        }
    }

    private func setupMainMenu() {
        let mainMenu = NSMenu()

        // App menu (Cmd+Q)
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu(title: "LED Mapping Camera")
        appMenu.addItem(withTitle: "Quit Camera View", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu

        // View menu (Grid, Mirror, Pin, Close, Fullscreen)
        let viewMenuItem = NSMenuItem()
        mainMenu.addItem(viewMenuItem)
        let viewMenu = NSMenu(title: "View")

        let gridItem = NSMenuItem(title: "Toggle Framing Grid", action: #selector(menuToggleGrid), keyEquivalent: "g")
        gridItem.target = self
        viewMenu.addItem(gridItem)

        let mirrorItem = NSMenuItem(title: "Toggle Mirror", action: #selector(menuToggleMirror), keyEquivalent: "m")
        mirrorItem.target = self
        viewMenu.addItem(mirrorItem)

        let pinItem = NSMenuItem(title: "Toggle Always on Top", action: #selector(menuTogglePin), keyEquivalent: "p")
        pinItem.target = self
        viewMenu.addItem(pinItem)

        viewMenu.addItem(NSMenuItem.separator())
        viewMenu.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        viewMenu.addItem(withTitle: "Toggle Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        viewMenuItem.submenu = viewMenu

        NSApp.mainMenu = mainMenu
    }

    @objc private func menuToggleGrid() {
        controller?.toggleGrid()
    }

    @objc private func menuToggleMirror() {
        controller?.toggleMirror()
    }

    @objc private func menuTogglePin() {
        controller?.togglePin()
    }
}

func runCameraViewApp(mode: CameraViewMode) -> Never {
    let app = NSApplication.shared
    app.setActivationPolicy(.regular)
    let delegate = CameraViewAppDelegate(mode: mode)
    app.delegate = delegate
    withExtendedLifetime(delegate) {
        app.run()
    }
    exit(0)
}
