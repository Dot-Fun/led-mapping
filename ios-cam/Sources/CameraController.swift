import Foundation
import AVFoundation
import CoreImage
import CoreMotion
import UIKit
import simd

struct CapturedFrame {
    let jpeg: Data
    let timestampNs: UInt64
    let width: Int
    let height: Int
}

struct CameraSettings {
    var manualExposure: Bool = false
    var exposureTimeNs: Int64 = 4_000_000 // 1/250s default when manual
    var iso: Float = 100.0
    var evCompensation: Float = 0.0
    var aeLock: Bool = false
    var awbLock: Bool = false
    var manualFocus: Bool = false
    var focusDistance: Float = 0.35 // diopters (~3m indoor default, mapped to lensPosition)
    var lensPosition: Float = 0.82 // iOS 0.0 (macro) .. 1.0 (infinity)
    var jpegQuality: Double = 0.85
}

final class CameraController: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "com.ledmapping.cam.session")
    private let captureQueue = DispatchQueue(label: "com.ledmapping.cam.capture", qos: .userInteractive)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let lock = NSLock()
    private let motionManager = CMMotionManager()

    private let onStatusChange: (String) -> Void
    /// Called on the main queue with the new physical orientation (0/90/180/270 clockwise).
    var onOrientationChange: ((Int) -> Void)?
    private var device: AVCaptureDevice?
    private var isRunning = false
    private var syntheticTimer: DispatchSourceTimer?

    private var rawWidth: Int = 1920
    private var rawHeight: Int = 1080
    private var latestJPEG: Data?
    private var latestPreviewJPEG: Data?
    private var latestTimestampNs: UInt64 = 0
    private var latestWidth: Int = 1080
    private var latestHeight: Int = 1920
    private var frameSeq: UInt64 = 0
    private var waiters: [(minSeq: UInt64, sem: DispatchSemaphore)] = []
    private var lastPreviewEncodeTime: CFTimeInterval = 0

    // Hardware intrinsics from kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix (raw sensor frame)
    private var hwIntrinsicFx: Double?
    private var hwIntrinsicFy: Double?
    private var hwIntrinsicCx: Double?
    private var hwIntrinsicCy: Double?
    private var formatHorizontalFovDeg: Double = 63.0

    // Orientation & gravity (thread-safe via lock)
    private var deviceOrientationDeg: Int = 0 // 0=portrait, 90=CW landscape, 180=upside-down, 270=CCW landscape
    private var lastGravityDevice: SIMD3<Double>?

    var settings = CameraSettings()
    private(set) var hardwareLevelName: String = "AVFOUNDATION"
    private(set) var supportsManualAe: Bool = false
    private(set) var supportsManualFocus: Bool = false
    private(set) var exposureMinNs: Int64 = 100_000
    private(set) var exposureMaxNs: Int64 = 100_000_000
    private(set) var isoMin: Int = 50
    private(set) var isoMax: Int = 3200
    private(set) var evMin: Int = -8
    private(set) var evMax: Int = 8

    init(onStatusChange: @escaping (String) -> Void) {
        self.onStatusChange = onStatusChange
        super.init()
    }

    func start() {
        startMotionTracking()
        sessionQueue.async { [weak self] in
            guard let self = self else { return }
            if self.session.inputs.isEmpty || self.session.outputs.isEmpty {
                self.configureAndStartSession()
            } else {
                // The preview layer and device settings survive a trip to Touch.
                self.session.startRunning()
                self.isRunning = true
                self.applyHardwareSettings()
            }
        }
    }

    func stop() {
        motionManager.stopDeviceMotionUpdates()
        sessionQueue.async {
            self.syntheticTimer?.cancel()
            self.syntheticTimer = nil
            if self.session.isRunning {
                self.session.stopRunning()
            }
            self.isRunning = false
            self.captureQueue.sync {
                self.lock.lock()
                defer { self.lock.unlock() }
                self.latestJPEG = nil
                self.latestPreviewJPEG = nil
                self.lastGravityDevice = nil
                for waiter in self.waiters { waiter.sem.signal() }
                self.waiters.removeAll()
            }
        }
    }

    // MARK: - CoreMotion Gravity & Orientation Tracking

    private func startMotionTracking() {
        guard motionManager.isDeviceMotionAvailable else { return }
        motionManager.deviceMotionUpdateInterval = 0.05 // 20 Hz
        motionManager.startDeviceMotionUpdates(to: OperationQueue()) { [weak self] motion, _ in
            guard let self = self, let motion = motion else { return }
            // CMDeviceMotion.gravity already points DOWNWARD in portrait device coords
            // (x=right, y=up, z=out-of-screen), normalized to ~1g.
            let raw = SIMD3<Double>(motion.gravity.x, motion.gravity.y, motion.gravity.z)
            var newOrientationDeg: Int?
            self.lock.lock()
            if let cur = self.lastGravityDevice {
                self.lastGravityDevice = 0.85 * cur + 0.15 * raw
            } else {
                self.lastGravityDevice = raw
            }
            // Snap physical orientation even if iOS Portrait Orientation Lock is enabled
            let g = self.lastGravityDevice!
            let planar = hypot(g.x, g.y)
            if planar > 0.35 {
                // Portrait upright has g=(0, -1) => atan2(0, +1) = 0 deg
                // Rotated 90 deg CW (top right) has g=(+1, 0) => atan2(+1, 0) = +90 deg
                // Upside-down has g=(0, +1) => atan2(0, -1) = 180 deg
                // Rotated 270 deg CW / 90 deg CCW (top left) has g=(-1, 0) => atan2(-1, 0) = -90 => 270 deg
                let rawDeg = (atan2(g.x, -g.y) * 180.0 / .pi + 360.0).truncatingRemainder(dividingBy: 360.0)
                let snapped = (Int((rawDeg + 45.0) / 90.0) * 90) % 360
                if snapped != self.deviceOrientationDeg {
                    self.deviceOrientationDeg = snapped
                    newOrientationDeg = snapped
                }
            }
            self.lock.unlock()
            if let deg = newOrientationDeg {
                self.notifyStatus()
                DispatchQueue.main.async { self.onOrientationChange?(deg) }
            }
        }
    }

    // MARK: - Session Setup

    private func configureAndStartSession() {
        let backDevice = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
            ?? AVCaptureDevice.default(for: .video)

        guard let cam = backDevice else {
            #if targetEnvironment(simulator)
            startSimulatorSyntheticFeed()
            #else
            notify("No back camera found on this device")
            #endif
            return
        }

        self.device = cam
        notify("Opening \(cam.localizedName)...")

        do {
            let input = try AVCaptureDeviceInput(device: cam)
            session.beginConfiguration()
            session.sessionPreset = .inputPriority

            if session.canAddInput(input) {
                session.addInput(input)
            }

            videoOutput.alwaysDiscardsLateVideoFrames = true
            videoOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
            videoOutput.setSampleBufferDelegate(self, queue: captureQueue)
            if session.canAddOutput(videoOutput) {
                session.addOutput(videoOutput)
            }

            if let conn = videoOutput.connection(with: .video) {
                // Keep native unrotated hardware sensor orientation (.landscapeRight on iOS back camera)
                // so intrinsic matrix and explicit CIImage orientation transforms stay exact.
                if conn.isVideoOrientationSupported {
                    conn.videoOrientation = .landscapeRight
                }
                if conn.isVideoStabilizationSupported {
                    conn.preferredVideoStabilizationMode = .off
                }
                if conn.isCameraIntrinsicMatrixDeliverySupported {
                    conn.isCameraIntrinsicMatrixDeliveryEnabled = true
                }
            }

            try selectBestFormat(for: cam)
            session.commitConfiguration()

            readDeviceCapabilities(cam)
            session.startRunning()
            isRunning = true
            notifyStatus()
        } catch {
            session.commitConfiguration()
            notify("Camera setup failed: \(error.localizedDescription)")
        }
    }

    private func selectBestFormat(for cam: AVCaptureDevice) throws {
        // Choose a rectangular (1.25..1.85 aspect) non-binned format closest to 1920w (max 2560w)
        // with the widest FOV for maximum LED coverage.
        let candidates = cam.formats.filter { fmt in
            let dims = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription)
            let w = Int(dims.width)
            let h = Int(dims.height)
            guard w >= 640, w <= 2560, h > 0 else { return false }
            let aspect = Double(w) / Double(h)
            return aspect >= 1.25 && aspect <= 1.85
        }

        let best = candidates.min { a, b in
            let da = CMVideoFormatDescriptionGetDimensions(a.formatDescription)
            let db = CMVideoFormatDescriptionGetDimensions(b.formatDescription)
            let distA = abs(Int(da.width) - 1920)
            let distB = abs(Int(db.width) - 1920)
            if distA != distB { return distA < distB }
            // Prefer wider FOV (e.g. full 4:3 sensor readout over cropped 16:9)
            if abs(a.videoFieldOfView - b.videoFieldOfView) > 0.5 {
                return a.videoFieldOfView > b.videoFieldOfView
            }
            if a.isVideoBinned != b.isVideoBinned {
                return !a.isVideoBinned
            }
            return Int(da.height) > Int(db.height)
        }

        try cam.lockForConfiguration()
        defer { cam.unlockForConfiguration() }
        if let fmt = best {
            cam.activeFormat = fmt
        }
        let activeDims = CMVideoFormatDescriptionGetDimensions(cam.activeFormat.formatDescription)
        lock.lock()
        rawWidth = Int(activeDims.width)
        rawHeight = Int(activeDims.height)
        if cam.activeFormat.videoFieldOfView > 1.0 {
            formatHorizontalFovDeg = Double(cam.activeFormat.videoFieldOfView)
        }
        lock.unlock()
    }

    private func readDeviceCapabilities(_ cam: AVCaptureDevice) {
        let fmt = cam.activeFormat
        let minExp = CMTimeGetSeconds(fmt.minExposureDuration)
        let maxExp = CMTimeGetSeconds(fmt.maxExposureDuration)
        lock.lock()
        hardwareLevelName = "AVFOUNDATION"
        supportsManualAe = cam.isExposureModeSupported(.custom)
        supportsManualFocus = cam.isFocusModeSupported(.locked) && cam.isLockingFocusWithCustomLensPositionSupported
        exposureMinNs = minExp.isFinite && minExp > 0 ? Int64(minExp * 1_000_000_000.0) : 100_000
        exposureMaxNs = maxExp.isFinite && maxExp > 0 ? Int64(maxExp * 1_000_000_000.0) : 500_000_000
        isoMin = Int(fmt.minISO.rounded(.down))
        isoMax = Int(fmt.maxISO.rounded(.up))
        evMin = Int(cam.minExposureTargetBias.rounded(.down))
        evMax = Int(cam.maxExposureTargetBias.rounded(.up))
        lock.unlock()
    }

    // MARK: - Simulator Synthetic Feed (for automated testing without hardware camera)

    private func startSimulatorSyntheticFeed() {
        lock.lock()
        hardwareLevelName = "SIMULATOR"
        supportsManualAe = true
        supportsManualFocus = true
        rawWidth = 1280
        rawHeight = 720
        lock.unlock()
        isRunning = true
        notifyStatus()

        let timer = DispatchSource.makeTimerSource(queue: captureQueue)
        timer.schedule(deadline: .now(), repeating: 0.1)
        timer.setEventHandler { [weak self] in
            self?.emitSyntheticFrame()
        }
        timer.resume()
        syntheticTimer = timer
    }

    private func emitSyntheticFrame() {
        lock.lock()
        let orientDeg = deviceOrientationDeg
        let quality = settings.jpegQuality
        let w = (orientDeg % 180 == 0) ? 720 : 1280
        let h = (orientDeg % 180 == 0) ? 1280 : 720
        let seq = frameSeq + 1
        lock.unlock()

        let rect = CGRect(x: 0, y: 0, width: w, height: h)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: rect.size, format: format)
        let img = renderer.image { ctx in
            UIColor(red: 0.06, green: 0.055, blue: 0.055, alpha: 1.0).setFill()
            ctx.fill(rect)
            // Subtle dotfun test pattern
            UIColor(red: 1.0, green: 0.235, blue: 0.0, alpha: 0.85).setFill()
            let dotX = CGFloat((Int(seq) * 17) % max(1, w - 80) + 40)
            let dotY = CGFloat(h / 2)
            ctx.cgContext.fillEllipse(in: CGRect(x: dotX - 14, y: dotY - 14, width: 28, height: 28))
        }
        guard let fullData = img.jpegData(compressionQuality: CGFloat(quality)) else { return }
        let previewData = img.jpegData(compressionQuality: 0.7) ?? fullData
        let ts = DispatchTime.now().uptimeNanoseconds

        lock.lock()
        latestJPEG = fullData
        latestPreviewJPEG = previewData
        latestTimestampNs = ts
        latestWidth = w
        latestHeight = h
        frameSeq += 1
        let curSeq = frameSeq
        var remaining: [(minSeq: UInt64, sem: DispatchSemaphore)] = []
        for waiter in waiters {
            if curSeq >= waiter.minSeq {
                waiter.sem.signal()
            } else {
                remaining.append(waiter)
            }
        }
        waiters = remaining
        lock.unlock()
    }

    // MARK: - Sample Buffer Capture

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let ts = DispatchTime.now().uptimeNanoseconds
        let pbW = CVPixelBufferGetWidth(pixelBuffer)
        let pbH = CVPixelBufferGetHeight(pixelBuffer)

        // Extract Apple factory per-frame camera intrinsic matrix if delivered
        if let attachment = CMGetAttachment(
            sampleBuffer,
            key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix,
            attachmentModeOut: nil
        ) as? Data, attachment.count >= MemoryLayout<simd_float3x3>.size {
            let matrix = attachment.withUnsafeBytes { $0.load(as: simd_float3x3.self) }
            let fx = Double(matrix.columns.0.x)
            let fy = Double(matrix.columns.1.y)
            let cx = Double(matrix.columns.2.x)
            let cy = Double(matrix.columns.2.y)
            if fx > 0 && fy > 0 {
                lock.lock()
                hwIntrinsicFx = fx
                hwIntrinsicFy = fy
                hwIntrinsicCx = cx
                hwIntrinsicCy = cy
                lock.unlock()
            }
        }

        lock.lock()
        rawWidth = pbW
        rawHeight = pbH
        let orientDeg = deviceOrientationDeg
        let quality = settings.jpegQuality
        let hasWaiters = !waiters.isEmpty
        let needInitial = (latestJPEG == nil)
        lock.unlock()

        let now = CACurrentMediaTime()
        let needPreview = (now - lastPreviewEncodeTime) >= 0.11

        // Only encode full-res JPEG when someone is waiting for /capture or we need initial/periodic cache;
        // encode lightweight preview JPEG at ~9 Hz to keep thermal/CPU load low on iPhone 6s!
        let needFull = hasWaiters || needInitial || (now - lastPreviewEncodeTime) >= 0.5
        if !needFull && !needPreview {
            return
        }

        let cgOrient = cgImageOrientation(for: orientDeg)
        let baseCI = CIImage(cvPixelBuffer: pixelBuffer).oriented(cgOrient)
        let outW = Int(baseCI.extent.width)
        let outH = Int(baseCI.extent.height)
        let colorSpace = CGColorSpaceCreateDeviceRGB()

        var fullJpegData: Data?
        if needFull {
            fullJpegData = ciContext.jpegRepresentation(
                of: baseCI,
                colorSpace: colorSpace,
                options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: quality]
            )
        }

        var previewJpegData: Data?
        if needPreview {
            lastPreviewEncodeTime = now
            let maxSide: CGFloat = 540.0
            let scale = min(1.0, maxSide / max(baseCI.extent.width, baseCI.extent.height))
            let scaledCI = scale < 0.99
                ? baseCI.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                : baseCI
            previewJpegData = ciContext.jpegRepresentation(
                of: scaledCI,
                colorSpace: colorSpace,
                options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.7]
            )
        }

        lock.lock()
        if let fj = fullJpegData {
            latestJPEG = fj
            latestTimestampNs = ts
            latestWidth = outW
            latestHeight = outH
            frameSeq += 1
        }
        if let pj = previewJpegData {
            latestPreviewJPEG = pj
        }
        let curSeq = frameSeq
        var remaining: [(minSeq: UInt64, sem: DispatchSemaphore)] = []
        for waiter in waiters {
            if curSeq >= waiter.minSeq {
                waiter.sem.signal()
            } else {
                remaining.append(waiter)
            }
        }
        waiters = remaining
        lock.unlock()
    }

    /// Maps clockwise physical orientation (0=portrait, 90=CW landscape, 180=upside-down, 270=CCW landscape)
    /// to CGImagePropertyOrientation for raw iOS back-camera sensor buffer (.landscapeRight).
    private func cgImageOrientation(for deg: Int) -> CGImagePropertyOrientation {
        switch deg {
        case 90:  return .down   // top of phone on right => raw sensor is upside-down => rotate 180
        case 180: return .left   // upside-down portrait => rotate 90 CCW
        case 270: return .up     // top of phone on left (home button right) => native upright
        default:  return .right  // portrait => rotate 90 CW
        }
    }

    private func currentJpegOrientationLocked() -> Int {
        // Matches Android convention: (90 + deviceOrientationDeg) % 360
        return (90 + deviceOrientationDeg) % 360
    }

    // MARK: - Frame Retrieval

    func grabFreshFrame(timeoutSec: Double = 3.5) -> CapturedFrame? {
        lock.lock()
        let targetSeq = frameSeq + 1
        let sem = DispatchSemaphore(value: 0)
        waiters.append((minSeq: targetSeq, sem: sem))
        lock.unlock()

        _ = sem.wait(timeout: .now() + timeoutSec)

        lock.lock()
        defer { lock.unlock() }
        guard let data = latestJPEG else { return nil }
        return CapturedFrame(jpeg: data, timestampNs: latestTimestampNs, width: latestWidth, height: latestHeight)
    }

    func grabLatestFrame() -> CapturedFrame? {
        lock.lock()
        defer { lock.unlock() }
        guard let data = latestJPEG else { return nil }
        return CapturedFrame(jpeg: data, timestampNs: latestTimestampNs, width: latestWidth, height: latestHeight)
    }

    func grabPreviewJpeg() -> Data? {
        lock.lock()
        defer { lock.unlock() }
        return latestPreviewJPEG ?? latestJPEG
    }

    // MARK: - Camera Presets & Config

    func applyLedScanPreset() {
        lock.lock()
        if supportsManualAe {
            settings.manualExposure = true
            settings.exposureTimeNs = 4_000_000 // 1/250s
            settings.iso = 100.0
            settings.aeLock = true
        } else {
            settings.manualExposure = false
            settings.evCompensation = Float(evMin)
            settings.aeLock = true
        }
        settings.awbLock = true
        if supportsManualFocus {
            settings.manualFocus = true
            settings.focusDistance = 0.35
            settings.lensPosition = 0.82
        }
        lock.unlock()
        applyHardwareSettings()
    }

    func applyAutoPreset() {
        lock.lock()
        settings.manualExposure = false
        settings.evCompensation = 0.0
        settings.aeLock = false
        settings.awbLock = false
        settings.manualFocus = false
        lock.unlock()
        applyHardwareSettings()
    }

    func applyConfigJson(_ obj: [String: Any]) -> [String: Any] {
        if let ledPreset = obj["led_preset"] as? Bool, ledPreset {
            applyLedScanPreset()
        } else if let autoPreset = obj["auto_preset"] as? Bool, autoPreset {
            applyAutoPreset()
        } else {
            lock.lock()
            if let v = obj["manual_exposure"] as? Bool { settings.manualExposure = v }
            if let v = obj["exposure_time_ns"] as? NSNumber { settings.exposureTimeNs = v.int64Value }
            if let v = obj["exposure_ms"] as? NSNumber {
                settings.exposureTimeNs = Int64(v.doubleValue * 1_000_000.0)
            }
            if let v = obj["iso"] as? NSNumber { settings.iso = v.floatValue }
            if let v = obj["ev_compensation"] as? NSNumber { settings.evCompensation = v.floatValue }
            if let v = obj["ae_lock"] as? Bool { settings.aeLock = v }
            if let v = obj["awb_lock"] as? Bool { settings.awbLock = v }
            if let v = obj["af_lock"] as? Bool { settings.manualFocus = v }
            if let v = obj["manual_focus"] as? Bool { settings.manualFocus = v }
            if let v = obj["lens_position"] as? NSNumber {
                settings.lensPosition = max(0.0, min(1.0, v.floatValue))
            } else if let v = obj["focus_distance"] as? NSNumber {
                // Convert Android diopters (0=infinity, 10=macro) to iOS lensPosition (1=infinity, 0=macro)
                let diopters = max(0.0, v.floatValue)
                settings.focusDistance = diopters
                settings.lensPosition = max(0.0, min(1.0, 1.0 - (diopters / 10.0)))
            }
            if let q = obj["jpeg_quality"] as? NSNumber {
                let d = q.doubleValue
                settings.jpegQuality = d > 1.0 ? max(0.3, min(0.98, d / 100.0)) : max(0.3, min(0.98, d))
            }
            lock.unlock()
            applyHardwareSettings()
        }

        lock.lock()
        let resp: [String: Any] = [
            "ok": true,
            "manual_exposure": settings.manualExposure && supportsManualAe,
            "exposure_time_ns": settings.exposureTimeNs,
            "iso": Int(settings.iso.rounded()),
            "ev_compensation": Int(settings.evCompensation.rounded()),
            "ae_lock": settings.aeLock,
            "awb_lock": settings.awbLock,
            "manual_focus": settings.manualFocus && supportsManualFocus,
            "focus_distance": settings.focusDistance,
            "lens_position": settings.lensPosition
        ]
        lock.unlock()
        return resp
    }

    private func applyHardwareSettings() {
        sessionQueue.async { [weak self] in
            guard let self = self else { return }
            self.lock.lock()
            let cur = self.settings
            let canManualAe = self.supportsManualAe
            let canManualAf = self.supportsManualFocus
            self.lock.unlock()

            guard let cam = self.device else {
                self.notifyStatus()
                return
            }

            do {
                try cam.lockForConfiguration()
                defer { cam.unlockForConfiguration() }

                // Exposure
                if cur.manualExposure && canManualAe {
                    let fmt = cam.activeFormat
                    let reqSec = Double(cur.exposureTimeNs) / 1_000_000_000.0
                    let minSec = CMTimeGetSeconds(fmt.minExposureDuration)
                    let maxSec = CMTimeGetSeconds(fmt.maxExposureDuration)
                    let clampedSec = max(minSec, min(maxSec, reqSec))
                    let duration = CMTimeMakeWithSeconds(clampedSec, preferredTimescale: 1_000_000_000)
                    let clampedIso = max(fmt.minISO, min(fmt.maxISO, cur.iso))
                    cam.setExposureModeCustom(duration: duration, iso: clampedIso, completionHandler: nil)
                } else {
                    let clampedEv = max(cam.minExposureTargetBias, min(cam.maxExposureTargetBias, cur.evCompensation))
                    cam.setExposureTargetBias(clampedEv, completionHandler: nil)
                    if cur.aeLock && cam.isExposureModeSupported(.locked) {
                        cam.exposureMode = .locked
                    } else if cam.isExposureModeSupported(.continuousAutoExposure) {
                        cam.exposureMode = .continuousAutoExposure
                    }
                }

                // White Balance
                if cur.awbLock && cam.isWhiteBalanceModeSupported(.locked) {
                    cam.whiteBalanceMode = .locked
                } else if cam.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                    cam.whiteBalanceMode = .continuousAutoWhiteBalance
                }

                // Focus
                if cur.manualFocus && canManualAf {
                    let lp = max(0.0, min(1.0, cur.lensPosition))
                    cam.setFocusModeLocked(lensPosition: lp, completionHandler: nil)
                } else if cam.isFocusModeSupported(.continuousAutoFocus) {
                    cam.focusMode = .continuousAutoFocus
                }
            } catch {
                self.notify("Config error: \(error.localizedDescription)")
                return
            }
            self.notifyStatus()
        }
    }

    // MARK: - Intrinsics, Gravity & /info JSON

    func buildIntrinsicsDict() -> [String: Any] {
        lock.lock()
        let rawW = Double(rawWidth)
        let rawH = Double(rawHeight)
        let orientDeg = deviceOrientationDeg
        let hwFx = hwIntrinsicFx
        let hwFy = hwIntrinsicFy
        let hwCx = hwIntrinsicCx
        let hwCy = hwIntrinsicCy
        let fovDeg = formatHorizontalFovDeg
        lock.unlock()

        let cgOrient = cgImageOrientation(for: orientDeg)
        let swapped = (cgOrient == .right || cgOrient == .left)
        let outW = swapped ? rawH : rawW
        let outH = swapped ? rawW : rawH

        let fxRaw: Double
        let fyRaw: Double
        let cxRaw: Double
        let cyRaw: Double
        let source: String

        if let fx = hwFx, let fy = hwFy, let cx = hwCx, let cy = hwCy {
            fxRaw = fx
            fyRaw = fy
            cxRaw = cx
            cyRaw = cy
            source = "avfoundation_intrinsic"
        } else {
            let f = rawW / (2.0 * tan(fovDeg * .pi / 360.0))
            fxRaw = f
            fyRaw = f
            cxRaw = rawW / 2.0
            cyRaw = rawH / 2.0
            source = "avfoundation_fov"
        }

        let fxOut: Double
        let fyOut: Double
        let cxOut: Double
        let cyOut: Double
        switch cgOrient {
        case .right: // 90 CW: (x, y) -> (rawH - y, x)
            fxOut = fyRaw
            fyOut = fxRaw
            cxOut = rawH - cyRaw
            cyOut = cxRaw
        case .left: // 90 CCW: (x, y) -> (y, rawW - x)
            fxOut = fyRaw
            fyOut = fxRaw
            cxOut = cyRaw
            cyOut = rawW - cxRaw
        case .down: // 180: (x, y) -> (rawW - x, rawH - y)
            fxOut = fxRaw
            fyOut = fyRaw
            cxOut = rawW - cxRaw
            cyOut = rawH - cyRaw
        default: // .up (0 deg)
            fxOut = fxRaw
            fyOut = fyRaw
            cxOut = cxRaw
            cyOut = cyRaw
        }

        return [
            "fx": fxOut,
            "fy": fyOut,
            "cx": cxOut.isFinite ? cxOut : outW / 2.0,
            "cy": cyOut.isFinite ? cyOut : outH / 2.0,
            "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
            "source": source
        ]
    }

    /// Convert CoreMotion gravity (already downward in portrait device frame: x=right, y=up, z=out-of-screen)
    /// into unit downward vector in upright OpenCV image coordinates (x=image right, y=image down, z=into scene).
    func getGravityInOpenCvCamCoords() -> [Double]? {
        lock.lock()
        let maybeG = lastGravityDevice
        let orientDeg = deviceOrientationDeg
        lock.unlock()

        guard let g = maybeG else { return nil }
        let norm = simd_length(g)
        guard norm > 0.1 else { return nil }

        // Downward gravity in portrait device frame
        let dx = g.x / norm
        let dy = g.y / norm
        let dz = g.z / norm

        // Portrait upright back-camera OpenCV coords: x_cam = +dx, y_cam = -dy, z_cam = -dz
        let px = dx
        let py = -dy
        let pz = -dz

        // Rotate (px, py) by -deviceOrientationDeg to match upright rotated JPEG axes
        switch orientDeg {
        case 90:  return [-py, px, pz]
        case 180: return [-px, -py, pz]
        case 270: return [py, -px, pz]
        default:  return [px, py, pz]
        }
    }

    func buildInfoDict(
        deviceId: String,
        deviceName: String,
        modelCode: String,
        ip: String,
        port: UInt16,
        batteryPct: Int
    ) -> [String: Any] {
        lock.lock()
        let orientDeg = deviceOrientationDeg
        let jpegOrient = currentJpegOrientationLocked()
        let swapped = (jpegOrient % 180) != 0
        let w = swapped ? rawHeight : rawWidth
        let h = swapped ? rawWidth : rawHeight
        let cur = settings
        let hw = hardwareLevelName
        let manAe = supportsManualAe
        let manAf = supportsManualFocus
        let eMin = exposureMinNs
        let eMax = exposureMaxNs
        let iMin = isoMin
        let iMax = isoMax
        let evLo = evMin
        let evHi = evMax
        lock.unlock()

        var info: [String: Any] = [
            "id": deviceId,
            "name": deviceName,
            "model": modelCode,
            "manufacturer": "Apple",
            "platform": "ios",
            "os_version": UIDevice.current.systemVersion,
            "hardware_level": hw,
            "ip": ip,
            "port": Int(port),
            "battery": batteryPct,
            "width": w,
            "height": h,
            "jpeg_orientation": jpegOrient,
            "device_orientation": orientDeg,
            "supports_manual_exposure": manAe,
            "supports_manual_focus": manAf,
            "ev_min": evLo,
            "ev_max": evHi,
            "exposure_min_ns": eMin,
            "exposure_max_ns": eMax,
            "iso_min": iMin,
            "iso_max": iMax,
            "current_config": [
                "manual_exposure": cur.manualExposure && manAe,
                "exposure_time_ns": cur.exposureTimeNs,
                "iso": Int(cur.iso.rounded()),
                "ev_compensation": Int(cur.evCompensation.rounded()),
                "ae_lock": cur.aeLock,
                "awb_lock": cur.awbLock,
                "manual_focus": cur.manualFocus && manAf,
                "focus_distance": cur.focusDistance,
                "lens_position": cur.lensPosition
            ],
            "intrinsics": buildIntrinsicsDict()
        ]
        if let g = getGravityInOpenCvCamCoords() {
            info["gravity_cam"] = g
        }
        return info
    }

    func statusSummary() -> String {
        lock.lock()
        let cur = settings
        let manAe = supportsManualAe
        let hw = hardwareLevelName
        let swapped = (currentJpegOrientationLocked() % 180) != 0
        let w = swapped ? rawHeight : rawWidth
        let h = swapped ? rawWidth : rawHeight
        let deg = deviceOrientationDeg
        lock.unlock()

        let mode: String
        if cur.manualExposure && manAe {
            let denom = max(1, Int64(1_000_000_000) / max(1, cur.exposureTimeNs))
            mode = "MANUAL 1/\(denom)s ISO \(Int(cur.iso.rounded()))"
        } else {
            mode = "AUTO EV=\(Int(cur.evCompensation.rounded())) AE_LOCK=\(cur.aeLock)"
        }
        return "\(hw) | \(w)x\(h) (\(deg)°) | \(mode)"
    }

    private func notifyStatus() {
        notify(statusSummary())
    }

    private func notify(_ msg: String) {
        DispatchQueue.main.async { [weak self] in
            self?.onStatusChange(msg)
        }
    }
}
