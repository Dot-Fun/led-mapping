import CoreAudio
import Foundation
import Synchronization

struct Reading {
    var t = 0.0, bass = 0.0, mid = 0.0, high = 0.0, level = 0.0
}

// One HAL producer and one main-thread consumer. Never block audio on JSON or stdout.
final class Meter: @unchecked Sendable {
    private let ring = UnsafeMutablePointer<Reading>.allocate(capacity: 64)
    private let head = Atomic<Int>(0), tail = Atomic<Int>(0)
    private let rate: Double, lowCoeff: Double, upperCoeff: Double
    private let window: Int
    private var low: [Double], upper: [Double]
    private var energy = Reading()
    private var frames = 0, samples = 0

    init(rate: Double, channels: Int) {
        self.rate = rate
        window = Int((rate / 100).rounded())
        lowCoeff = 1 - exp(-2 * .pi * 180 / rate)
        upperCoeff = 1 - exp(-2 * .pi * 2500 / rate)
        low = Array(repeating: 0, count: channels)
        upper = Array(repeating: 0, count: channels)
        ring.initialize(repeating: Reading(), count: 64)
    }

    deinit {
        ring.deinitialize(count: 64)
        ring.deallocate()
    }

    func pop() -> Reading? {
        let i = tail.load(ordering: .relaxed)
        guard i != head.load(ordering: .acquiring) else { return nil }
        let reading = ring[i]
        tail.store((i + 1) % 64, ordering: .releasing)
        return reading
    }

    func consume(_ input: UnsafePointer<AudioBufferList>, start: Double) {
        let buffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: input))
        guard let first = buffers.first, first.mNumberChannels > 0 else { return }
        let count = Int(first.mDataByteSize) / 4 / Int(first.mNumberChannels)
        for i in 0..<count {
            var channel = 0
            for buffer in buffers {
                let n = Int(buffer.mNumberChannels)
                defer { channel += n }
                guard let raw = buffer.mData, (i + 1) * n <= Int(buffer.mDataByteSize) / 4 else { continue }
                let values = raw.assumingMemoryBound(to: Float.self)
                // Filter before combining energies so opposite stereo phases cannot cancel.
                for c in 0..<n where channel + c < low.count {
                    let x = Double(values[i * n + c])
                    guard x.isFinite else { continue }
                    let k = channel + c
                    low[k] += lowCoeff * (x - low[k])
                    upper[k] += upperCoeff * (x - upper[k])
                    let mid = upper[k] - low[k], high = x - upper[k]
                    energy.bass += low[k] * low[k]
                    energy.mid += mid * mid
                    energy.high += high * high
                    energy.level += x * x
                    samples += 1
                }
            }
            frames += 1
            if frames == window {
                let index = head.load(ordering: .relaxed)
                let next = (index + 1) % 64
                if next != tail.load(ordering: .acquiring) {
                    let divisor = Double(max(samples, 1))
                    func rms(_ sum: Double) -> Double { min(1, sqrt(sum / divisor)) }
                    ring[index] = Reading(t: start + (Double(i + 1) - Double(window) / 2) / rate,
                                          bass: rms(energy.bass), mid: rms(energy.mid),
                                          high: rms(energy.high), level: rms(energy.level))
                    head.store(next, ordering: .releasing)
                }
                frames = 0
                samples = 0
                energy = Reading()
            }
        }
    }
}

func testMeter() {
    for frequency in [0.0, 50, 800, 10000] {
        let meter = Meter(rate: 48000, channels: 2)
        var stereo = [Float]()
        for i in 0..<4800 {
            let x = Float(0.5 * sin(2 * .pi * frequency * Double(i) / 48000))
            stereo.append(contentsOf: [x, -x])
        }
        stereo.withUnsafeMutableBytes { bytes in
            var input = AudioBufferList(mNumberBuffers: 1, mBuffers: AudioBuffer(
                mNumberChannels: 2, mDataByteSize: UInt32(bytes.count), mData: bytes.baseAddress))
            meter.consume(&input, start: 3)
        }
        for i in 0..<10 {
            guard let r = meter.pop() else { fatalError("missing level") }
            precondition(abs(r.t - (3.005 + Double(i) / 100)) < 1e-8)
            precondition(abs(r.level - (frequency == 0 ? 0 : sqrt(0.125))) < 0.001)
            if i == 9 {
                let strongest = max(r.bass, r.mid, r.high)
                precondition(strongest == (frequency < 180 ? r.bass : frequency < 2500 ? r.mid : r.high))
            }
        }
        precondition(meter.pop() == nil)
    }
}
