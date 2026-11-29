import Foundation
import Darwin

final class DiscoveryBeacon {
    private let udpBeaconPort: UInt16
    private let payloadProvider: () -> [String: Any]
    private var timer: DispatchSourceTimer?
    private let queue = DispatchQueue(label: "com.ledmapping.cam.beacon")

    init(udpBeaconPort: UInt16 = 8089, payloadProvider: @escaping () -> [String: Any]) {
        self.udpBeaconPort = udpBeaconPort
        self.payloadProvider = payloadProvider
    }

    func start() {
        stop()
        let t = DispatchSource.makeTimerSource(queue: queue)
        t.schedule(deadline: .now() + 0.5, repeating: 2.0)
        t.setEventHandler { [weak self] in
            self?.broadcastOnce()
        }
        t.resume()
        self.timer = t
    }

    func broadcastNow() {
        queue.async { [weak self] in
            self?.broadcastOnce()
        }
    }

    func stop() {
        timer?.cancel()
        timer = nil
    }

    private func broadcastOnce() {
        let payload = payloadProvider()
        guard let data = try? JSONSerialization.data(withJSONObject: payload, options: []) else { return }

        let fd = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
        guard fd >= 0 else { return }
        defer { close(fd) }

        var yes: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_BROADCAST, &yes, socklen_t(MemoryLayout<Int32>.size))

        var targets = Set<String>(["255.255.255.255"])
        if let subnetBcast = NetworkUtils.wifiBroadcastIPv4() {
            targets.insert(subnetBcast)
        }

        for targetIP in targets {
            var addr = sockaddr_in()
            addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_port = udpBeaconPort.bigEndian
            addr.sin_addr.s_addr = inet_addr(targetIP)

            data.withUnsafeBytes { rawBuf in
                guard let base = rawBuf.baseAddress else { return }
                withUnsafePointer(to: &addr) { aPtr in
                    aPtr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                        _ = sendto(fd, base, data.count, 0, saPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
                    }
                }
            }
        }
    }
}

enum NetworkUtils {
    /// Prefer en0 (Wi-Fi) IPv4 address, falling back to any non-loopback non-link-local IPv4.
    static func localIPv4() -> String {
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return "127.0.0.1" }
        defer { freeifaddrs(ifaddr) }

        var fallback: String?
        var ptr: UnsafeMutablePointer<ifaddrs>? = first
        while let cur = ptr {
            let flags = Int32(cur.pointee.ifa_flags)
            if (flags & (IFF_UP | IFF_RUNNING | IFF_LOOPBACK)) == (IFF_UP | IFF_RUNNING),
               let sa = cur.pointee.ifa_addr, sa.pointee.sa_family == UInt8(AF_INET) {
                var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                if getnameinfo(sa, socklen_t(sa.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 {
                    let ip = String(cString: host)
                    if !ip.hasPrefix("127.") && !ip.hasPrefix("169.254.") {
                        let name = String(cString: cur.pointee.ifa_name)
                        if name == "en0" {
                            return ip
                        }
                        if fallback == nil {
                            fallback = ip
                        }
                    }
                }
            }
            ptr = cur.pointee.ifa_next
        }
        return fallback ?? "127.0.0.1"
    }

    static func wifiBroadcastIPv4() -> String? {
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return nil }
        defer { freeifaddrs(ifaddr) }

        var fallback: String?
        var ptr: UnsafeMutablePointer<ifaddrs>? = first
        while let cur = ptr {
            let flags = Int32(cur.pointee.ifa_flags)
            if (flags & (IFF_UP | IFF_RUNNING | IFF_BROADCAST | IFF_LOOPBACK)) == (IFF_UP | IFF_RUNNING | IFF_BROADCAST),
               let sa = cur.pointee.ifa_addr, sa.pointee.sa_family == UInt8(AF_INET),
               let dst = cur.pointee.ifa_dstaddr, dst.pointee.sa_family == UInt8(AF_INET) {
                var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                if getnameinfo(dst, socklen_t(dst.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 {
                    let bcast = String(cString: host)
                    let name = String(cString: cur.pointee.ifa_name)
                    if name == "en0" {
                        return bcast
                    }
                    if fallback == nil {
                        fallback = bcast
                    }
                }
            }
            ptr = cur.pointee.ifa_next
        }
        return fallback
    }

    static func hardwareModelCode() -> String {
        var sysinfo = utsname()
        uname(&sysinfo)
        return withUnsafePointer(to: &sysinfo.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: Int(_SYS_NAMELEN)) {
                String(cString: $0)
            }
        }
    }
}
