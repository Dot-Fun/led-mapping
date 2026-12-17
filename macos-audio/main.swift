import AVFoundation
import CoreAudio
import Foundation

if CommandLine.arguments.contains("--self-test") {
    testMeter()
    print("StudioAudio meter tests passed")
    exit(0)
}

func send(_ event: [String: Any]) {
    guard var data = try? JSONSerialization.data(withJSONObject: event) else { return }
    data.append(10)
    FileHandle.standardOutput.write(data)
}

struct Failure: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

let hardware = AudioHardwareSystem.shared

final class Input {
    let device: AudioHardwareDevice
    let meter: Meter
    private var proc: AudioDeviceIOProcID?

    init(_ device: AudioHardwareDevice) throws {
        self.device = device
        let formats = try device.streams.filter { try $0.direction == .input }.map { try $0.virtualFormat }
        guard let rate = formats.first?.mSampleRate, rate >= 8000, rate <= 768000,
              formats.allSatisfy({ $0.mFormatID == kAudioFormatLinearPCM &&
                  $0.mFormatFlags & kAudioFormatFlagIsFloat != 0 && $0.mBitsPerChannel == 32 &&
                  $0.mSampleRate == rate }) else { throw Failure("Expected floating-point PCM input.") }
        meter = Meter(rate: rate, channels: formats.reduce(0) { $0 + Int($1.mChannelsPerFrame) })
        let result = AudioDeviceCreateIOProcIDWithBlock(&proc, device.id, nil) { [meter] _, input, time, _, _ in
            guard time.pointee.mFlags.contains(.hostTimeValid) else { return }
            let start = Double(AudioConvertHostTimeToNanos(time.pointee.mHostTime)) * 1e-9
            meter.consume(input, start: start)
        }
        guard result == noErr, let proc else { throw Failure("Could not create audio input (\(result)).") }
        try device.start(IOProcID: proc)
    }

    deinit {
        if let proc {
            try? device.stop(IOProcID: proc)
            AudioDeviceDestroyIOProcID(device.id, proc)
        }
    }
}

struct Route: Equatable {
    let id: AudioObjectID
    let uid: String
    let rate: Double
    let streamIDs: [AudioObjectID]

    init(_ device: AudioHardwareDevice) throws {
        id = device.id
        uid = try device.uid
        rate = try device.nominalSampleRate
        streamIDs = try device.streams.filter { try $0.direction == .output }.map(\.id)
        guard rate > 0, !streamIDs.isEmpty else { throw Failure("Default output is unavailable.") }
    }

    func announce(_ device: AudioHardwareDevice) throws {
        let transport: String
        switch try device.transportType {
        case kAudioDeviceTransportTypeBluetooth, kAudioDeviceTransportTypeBluetoothLE: transport = "bluetooth"
        case kAudioDeviceTransportTypeBuiltIn: transport = "built-in"
        case kAudioDeviceTransportTypeAirPlay: transport = "airplay"
        default: transport = "other"
        }
        let streamLatency = streamIDs.map { (try? AudioHardwareStream(id: $0).latency) ?? 0 }.max() ?? 0
        let frames = ((try? device.outputLatency) ?? 0) + streamLatency
        send(["type": "route", "uid": uid, "name": try device.name, "transport": transport,
              "latency_ms": Double(frames) * 1000 / rate])
    }
}

final class OutputTap {
    let route: Route
    private var taps = [AudioHardwareTap]()
    private var aggregate: AudioHardwareAggregateDevice?
    private(set) var input: Input?

    init(_ route: Route) throws {
        self.route = route
        for index in route.streamIDs.indices {
            let description = CATapDescription(excludingProcesses: [], deviceUID: route.uid, stream: UInt(index))
            description.name = "StudioAudio"
            description.isPrivate = true
            description.muteBehavior = .unmuted
            guard let tap = try hardware.makeProcessTap(description: description) else {
                throw Failure("Unable to tap default output.")
            }
            taps.append(tap)
        }
        let list = try taps.map { [kAudioSubTapUIDKey: try $0.uid] }
        aggregate = try hardware.makeAggregateDevice(description: [
            kAudioAggregateDeviceNameKey: "StudioAudio",
            kAudioAggregateDeviceUIDKey: UUID().uuidString,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceTapListKey: list
        ])
        guard let aggregate else { throw Failure("Unable to open private audio device.") }
        input = try Input(aggregate)
    }

    deinit {
        input = nil
        if let aggregate { try? hardware.destroyAggregateDevice(aggregate) }
        for tap in taps { try? hardware.destroyProcessTap(tap) }
    }
}

var output: OutputTap?
var mic: Input?
var calibration: UUID?

func finishCalibration(_ message: String? = nil) {
    guard calibration != nil else { return }
    calibration = nil
    mic = nil
    if let message { send(["type": "mic_error", "message": message]) }
    else { send(["type": "mic_done"]) }
}

func calibrate() {
    guard calibration == nil else { return }
    let token = UUID()
    calibration = token
    AVCaptureDevice.requestAccess(for: .audio) { allowed in
        DispatchQueue.main.async {
            guard calibration == token else { return }
            guard allowed else {
                finishCalibration("Allow Microphone access in System Settings → Privacy & Security.")
                return
            }
            do {
                guard let device = try hardware.devices.first(where: {
                    (try? $0.transportType) == kAudioDeviceTransportTypeBuiltIn &&
                    (try? $0.inputStreamConfiguration.contains { $0.mNumberChannels > 0 }) == true
                }) else { throw Failure("No built-in microphone available.") }
                mic = try Input(device)
                DispatchQueue.main.asyncAfter(deadline: .now() + 8) {
                    if calibration == token { finishCalibration() }
                }
            } catch { finishCalibration(error.localizedDescription) }
        }
    }
}

func refreshRoute() {
    do {
        guard let device = try hardware.defaultOutputDevice else { throw Failure("No default output.") }
        let route = try Route(device)
        guard route != output?.route else { return }
        finishCalibration("Output changed during calibration.")
        output = nil
        output = try OutputTap(route)
        try route.announce(device)
    } catch {
        output = nil
        finishCalibration("Output unavailable during calibration.")
        send(["type": "error", "message": "\(error.localizedDescription) Check System Settings → Privacy & Security → Screen & System Audio Recording."])
    }
}

let timer = DispatchSource.makeTimerSource(queue: .main)
timer.schedule(deadline: .now(), repeating: .milliseconds(10))
var ticks = 0
timer.setEventHandler {
    if ticks % 50 == 0 { refreshRoute() }
    ticks += 1
    while let r = output?.input?.meter.pop() {
        send(["type": "sample", "t": r.t, "bass": r.bass, "mid": r.mid, "high": r.high, "level": r.level])
    }
    while let r = mic?.meter.pop() {
        send(["type": "mic", "t": r.t, "level": r.level])
    }
}
timer.resume()
DispatchQueue.global().async {
    while let line = readLine() {
        if line == "calibrate" { DispatchQueue.main.async { calibrate() } }
    }
    DispatchQueue.main.async {
        mic = nil
        output = nil
        exit(0)
    }
}
dispatchMain()
