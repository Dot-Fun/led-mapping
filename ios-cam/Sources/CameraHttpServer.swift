import Darwin
import Foundation
import Network

final class CameraHttpServer {
    // MARK: - Request Origin & X-Studio-Host Security Policy

    private static let maxStudioHostUrlLength = 256

    static func shouldRejectOrigin(_ originHeader: String?) -> Bool {
        guard let origin = originHeader else { return false }
        return !origin.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    static func isValidStudioHostUrl(_ url: String) -> Bool {
        return normalizeStudioHostUrl(url) != nil
    }

    static func normalizeStudioHostUrl(_ url: String) -> String? {
        guard !url.isEmpty, url.count <= maxStudioHostUrlLength else { return nil }
        for scalar in url.unicodeScalars {
            if scalar.value < 0x20 || scalar.value == 0x7F || CharacterSet.whitespacesAndNewlines.contains(scalar) {
                return nil
            }
        }
        guard !url.contains("?"), !url.contains("#") else { return nil }

        guard let schemeRange = url.range(of: "://") else { return nil }
        let afterScheme = url[schemeRange.upperBound...]
        let authoritySlice = afterScheme.hasSuffix("/") ? afterScheme.dropLast() : afterScheme
        guard !authoritySlice.isEmpty,
              !authoritySlice.contains("@"),
              !authoritySlice.contains("/"),
              !authoritySlice.hasSuffix(":") else {
            return nil
        }

        guard let comps = URLComponents(string: url),
              let scheme = comps.scheme?.lowercased(),
              scheme == "http" || scheme == "https" else {
            return nil
        }

        guard comps.user == nil,
              comps.password == nil,
              comps.percentEncodedUser == nil,
              comps.percentEncodedPassword == nil,
              comps.query == nil,
              comps.percentEncodedQuery == nil,
              comps.fragment == nil,
              comps.percentEncodedFragment == nil else {
            return nil
        }

        if let port = comps.port, !(1...65535).contains(port) {
            return nil
        }

        let path = comps.percentEncodedPath
        guard path.isEmpty || path == "/" else { return nil }

        guard let rawHost = comps.host, !rawHost.isEmpty else { return nil }
        let isBracketedIPv6 = authoritySlice.hasPrefix("[")
        let unbracketedHost: String
        if rawHost.hasPrefix("[") && rawHost.hasSuffix("]") {
            unbracketedHost = String(rawHost.dropFirst().dropLast())
        } else {
            unbracketedHost = rawHost
        }
        let lowerHost = unbracketedHost.lowercased()

        let hostAllowed: Bool
        if scheme == "https" {
            hostAllowed = isValidHost(lowerHost, isIPv6: isBracketedIPv6 || lowerHost.contains(":"))
        } else {
            hostAllowed = isAllowedCleartextStudioHost(lowerHost, isIPv6: isBracketedIPv6 || lowerHost.contains(":"))
        }
        guard hostAllowed else { return nil }

        return url.hasSuffix("/") ? String(url.dropLast()) : url
    }

    private static func isValidHost(_ lowerHost: String, isIPv6: Bool) -> Bool {
        if isIPv6 {
            return isValidIPv6Literal(lowerHost)
        }
        if parseStrictIPv4(lowerHost) != nil {
            return true
        }
        let parts = lowerHost.split(separator: ".", omittingEmptySubsequences: false)
        if parts.allSatisfy({ !$0.isEmpty && $0.allSatisfy({ $0.isASCII && $0.isNumber }) }) {
            return false
        }
        return isValidDnsHostname(lowerHost)
    }

    private static func isAllowedCleartextStudioHost(_ lowerHost: String, isIPv6: Bool) -> Bool {
        if isIPv6 {
            return isIPv6Loopback(lowerHost)
        }
        if lowerHost == "localhost" {
            return true
        }
        if lowerHost.hasSuffix(".local"), lowerHost.count > ".local".count {
            return isValidDnsHostname(lowerHost)
        }
        guard let octets = parseStrictIPv4(lowerHost) else { return false }
        let a = octets[0]
        let b = octets[1]
        return a == 10 ||
            (a == 172 && (16...31).contains(b)) ||
            (a == 192 && b == 168) ||
            (a == 100 && (64...127).contains(b)) ||
            a == 127
    }

    private static func parseStrictIPv4(_ host: String) -> [Int]? {
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return nil }
        var out: [Int] = []
        out.reserveCapacity(4)
        for p in parts {
            guard !p.isEmpty, p.count <= 3 else { return nil }
            if p.count > 1 && p.first == "0" { return nil }
            guard p.allSatisfy({ $0.isASCII && $0.isNumber }),
                  let v = Int(p),
                  (0...255).contains(v) else {
                return nil
            }
            out.append(v)
        }
        return out
    }

    private static func isValidDnsHostname(_ lowerHost: String) -> Bool {
        guard !lowerHost.isEmpty, lowerHost.count <= 253 else { return false }
        let labels = lowerHost.split(separator: ".", omittingEmptySubsequences: false)
        for label in labels {
            guard !label.isEmpty, label.count <= 63 else { return false }
            guard let first = label.first, let last = label.last,
                  first != "-", last != "-" else {
                return false
            }
            for ch in label {
                let isValidChar = ch.asciiValue.map {
                    ($0 >= 97 && $0 <= 122) || ($0 >= 48 && $0 <= 57) || $0 == 45
                } ?? false
                if !isValidChar { return false }
            }
        }
        if labels.count > 1, let last = labels.last, last.allSatisfy({ $0.isASCII && $0.isNumber }) {
            return false
        }
        if labels.count == 1, labels[0].allSatisfy({ $0.isASCII && $0.isNumber }) {
            return false
        }
        return true
    }

    private static func isValidIPv6Literal(_ lowerHost: String) -> Bool {
        guard lowerHost.contains(":") else { return false }
        for ch in lowerHost {
            let valid = ch.asciiValue.map {
                ($0 >= 48 && $0 <= 57) || ($0 >= 97 && $0 <= 102) || $0 == 58
            } ?? false
            if !valid { return false }
        }
        var addr = in6_addr()
        return inet_pton(AF_INET6, lowerHost, &addr) == 1
    }

    private static func isIPv6Loopback(_ lowerHost: String) -> Bool {
        guard lowerHost.contains(":") else { return false }
        for ch in lowerHost {
            let valid = ch.asciiValue.map {
                ($0 >= 48 && $0 <= 57) || ($0 >= 97 && $0 <= 102) || $0 == 58
            } ?? false
            if !valid { return false }
        }
        var addr = in6_addr()
        guard inet_pton(AF_INET6, lowerHost, &addr) == 1 else { return false }
        return withUnsafeBytes(of: &addr) { raw in
            guard raw.count == 16 else { return false }
            for i in 0..<15 {
                if raw[i] != 0 { return false }
            }
            return raw[15] == 1
        }
    }
    private let preferredPort: UInt16
    private let serviceName: String
    private let controller: CameraController
    private let infoProvider: () -> [String: Any]
    private let onHostDiscovered: (String) -> Void
    private let onPortBound: (UInt16) -> Void

    private var listener: NWListener?
    private let queue = DispatchQueue(label: "com.ledmapping.cam.http", attributes: .concurrent)
    private(set) var boundPort: UInt16 = 8788

    init(
        preferredPort: UInt16 = 8788,
        serviceName: String,
        controller: CameraController,
        infoProvider: @escaping () -> [String: Any],
        onHostDiscovered: @escaping (String) -> Void,
        onPortBound: @escaping (UInt16) -> Void
    ) {
        self.preferredPort = preferredPort
        self.serviceName = serviceName
        self.controller = controller
        self.infoProvider = infoProvider
        self.onHostDiscovered = onHostDiscovered
        self.onPortBound = onPortBound
    }

    func start() {
        tryBind(portCandidate: preferredPort)
    }

    private func tryBind(portCandidate: UInt16) {
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true

        let newListener: NWListener
        do {
            if portCandidate > 0, let nwPort = NWEndpoint.Port(rawValue: portCandidate) {
                newListener = try NWListener(using: params, on: nwPort)
            } else {
                newListener = try NWListener(using: params)
            }
        } catch {
            retryNextPort(after: portCandidate)
            return
        }

        // Advertise _ledcam._tcp over Bonjour / mDNS automatically on the exact bound port
        newListener.service = NWListener.Service(name: serviceName, type: "_ledcam._tcp")

        newListener.stateUpdateHandler = { [weak self] state in
            guard let self = self else { return }
            switch state {
            case .ready:
                if let p = newListener.port?.rawValue {
                    self.boundPort = p
                    self.onPortBound(p)
                }
            case .failed:
                newListener.cancel()
                self.retryNextPort(after: portCandidate)
            default:
                break
            }
        }

        newListener.newConnectionHandler = { [weak self] conn in
            self?.handleConnection(conn)
        }

        self.listener = newListener
        newListener.start(queue: queue)
    }

    private func retryNextPort(after failedPort: UInt16) {
        if failedPort >= preferredPort && failedPort < preferredPort + 10 {
            tryBind(portCandidate: failedPort + 1)
        } else if failedPort != 0 {
            tryBind(portCandidate: 0)
        }
    }

    func stop() {
        listener?.cancel()
        listener = nil
    }

    // MARK: - Connection & Full HTTP Request Buffering

    private func handleConnection(_ conn: NWConnection) {
        conn.start(queue: queue)
        receiveMore(conn: conn, buffer: Data())
    }

    private func receiveMore(conn: NWConnection, buffer: Data) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self = self else {
                conn.cancel()
                return
            }
            if error != nil {
                conn.cancel()
                return
            }
            var acc = buffer
            if let d = data {
                acc.append(d)
            }
            if acc.count > 1_048_576 {
                self.sendJSON(conn, status: 413, object: ["error": "Request too large"])
                return
            }

            let sep = Data("\r\n\r\n".utf8)
            if let range = acc.range(of: sep) {
                let headerData = acc[..<range.lowerBound]
                let bodyStart = range.upperBound
                let contentLength = self.parseContentLength(headerData: headerData)
                let bodyReceived = acc.count - bodyStart
                if bodyReceived >= contentLength || isComplete {
                    self.processRequest(
                        headerData: Data(headerData),
                        bodyData: Data(acc[bodyStart..<min(acc.count, bodyStart + max(0, contentLength))]),
                        conn: conn
                    )
                    return
                }
            } else if isComplete || acc.isEmpty {
                conn.cancel()
                return
            }
            self.receiveMore(conn: conn, buffer: acc)
        }
    }

    private func parseContentLength(headerData: Data) -> Int {
        guard let str = String(data: headerData, encoding: .utf8) else { return 0 }
        for line in str.components(separatedBy: "\r\n").dropFirst() {
            guard let idx = line.firstIndex(of: ":") else { continue }
            let name = line[..<idx].trimmingCharacters(in: .whitespaces)
            if name.caseInsensitiveCompare("Content-Length") == .orderedSame {
                let val = line[line.index(after: idx)...].trimmingCharacters(in: .whitespaces)
                return Int(val) ?? 0
            }
        }
        return 0
    }

    private func processRequest(headerData: Data, bodyData: Data, conn: NWConnection) {
        guard let headerStr = String(data: headerData, encoding: .utf8) else {
            sendJSON(conn, status: 400, object: ["error": "Invalid UTF-8"])
            return
        }
        let lines = headerStr.components(separatedBy: "\r\n")
        guard let reqLine = lines.first else {
            conn.cancel()
            return
        }
        let tokens = reqLine.split(separator: " ")
        guard tokens.count >= 2 else {
            conn.cancel()
            return
        }
        let method = String(tokens[0])
        let fullPath = String(tokens[1])

        // Reject browser cross-origin requests and strictly validate X-Studio-Host
        var rejectOrigin = false
        var studioHostCandidate: String?
        for line in lines.dropFirst() {
            guard let idx = line.firstIndex(of: ":") else { continue }
            let hName = line[..<idx].trimmingCharacters(in: .whitespaces)
            let hVal = line[line.index(after: idx)...].trimmingCharacters(in: .whitespaces)
            if hName.caseInsensitiveCompare("Origin") == .orderedSame {
                if Self.shouldRejectOrigin(hVal) {
                    rejectOrigin = true
                }
            } else if hName.caseInsensitiveCompare("X-Studio-Host") == .orderedSame {
                studioHostCandidate = hVal
            }
        }

        if rejectOrigin {
            sendJSON(conn, status: 403, object: ["error": "Cross-origin requests are not allowed"])
            return
        }

        if let rawHost = studioHostCandidate,
           let normalized = Self.normalizeStudioHostUrl(rawHost) {
            onHostDiscovered(normalized)
        }

        let comps = URLComponents(string: "http://localhost" + fullPath)
        let path = comps?.path ?? fullPath
        var query: [String: String] = [:]
        for item in comps?.queryItems ?? [] {
            query[item.name] = item.value ?? ""
        }

        if method == "OPTIONS" {
            sendEmpty(conn, status: 204)
            return
        }

        switch path {
        case "/health":
            sendJSON(conn, status: 200, object: ["ok": true])

        case "/info":
            sendJSON(conn, status: 200, object: infoProvider())

        case "/config":
            var bodyDict: [String: Any] = [:]
            if !bodyData.isEmpty,
               let parsed = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any] {
                bodyDict = parsed
            }
            let res = controller.applyConfigJson(bodyDict)
            sendJSON(conn, status: 200, object: res)

        case "/capture":
            let fresh = query["fresh"] != "0"
            let frame = fresh ? controller.grabFreshFrame(timeoutSec: 3.5) : controller.grabLatestFrame()
            guard let f = frame else {
                sendJSON(conn, status: 503, object: ["error": "No frame available"])
                return
            }
            sendJPEG(conn, data: f.jpeg, timestampNs: f.timestampNs, width: f.width, height: f.height)

        case "/preview":
            streamMJPEG(conn)

        default:
            sendJSON(conn, status: 404, object: ["error": "Not found: \(path)"])
        }
    }

    // MARK: - HTTP Responses

    private func reasonPhrase(for status: Int) -> String {
        switch status {
        case 200: return "OK"
        case 204: return "No Content"
        case 400: return "Bad Request"
        case 403: return "Forbidden"
        case 404: return "Not Found"
        case 413: return "Payload Too Large"
        case 503: return "Service Unavailable"
        default: return "OK"
        }
    }

    private func sendEmpty(_ conn: NWConnection, status: Int) {
        let header = "HTTP/1.1 \(status) \(reasonPhrase(for: status))\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        conn.send(content: Data(header.utf8), completion: .contentProcessed { _ in conn.cancel() })
    }

    private func sendJSON(_ conn: NWConnection, status: Int, object: Any) {
        let body = (try? JSONSerialization.data(withJSONObject: object, options: [])) ?? Data("{}".utf8)
        let header = "HTTP/1.1 \(status) \(reasonPhrase(for: status))\r\nContent-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        var payload = Data(header.utf8)
        payload.append(body)
        conn.send(content: payload, completion: .contentProcessed { _ in conn.cancel() })
    }

    private func sendJPEG(_ conn: NWConnection, data: Data, timestampNs: UInt64, width: Int, height: Int) {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nX-Capture-Timestamp-Ns: \(timestampNs)\r\nX-Frame-Width: \(width)\r\nX-Frame-Height: \(height)\r\nContent-Length: \(data.count)\r\nConnection: close\r\n\r\n"
        var payload = Data(header.utf8)
        payload.append(data)
        conn.send(content: payload, completion: .contentProcessed { _ in conn.cancel() })
    }

    private func streamMJPEG(_ conn: NWConnection) {
        let boundary = "ledcamframe"
        let header = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=\(boundary)\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
        conn.send(content: Data(header.utf8), completion: .contentProcessed { [weak self] err in
            if err != nil {
                conn.cancel()
                return
            }
            self?.sendNextMJPEGFrame(conn: conn, boundary: boundary)
        })
    }

    private func sendNextMJPEGFrame(conn: NWConnection, boundary: String) {
        if case .cancelled = conn.state { return }
        if case .failed = conn.state { return }
        if let jpeg = controller.grabPreviewJpeg() {
            let partHeader = "--\(boundary)\r\nContent-Type: image/jpeg\r\nContent-Length: \(jpeg.count)\r\n\r\n"
            var chunk = Data(partHeader.utf8)
            chunk.append(jpeg)
            chunk.append(Data("\r\n".utf8))
            conn.send(content: chunk, completion: .contentProcessed { [weak self] err in
                if err != nil {
                    conn.cancel()
                    return
                }
                self?.queue.asyncAfter(deadline: .now() + 0.125) {
                    self?.sendNextMJPEGFrame(conn: conn, boundary: boundary)
                }
            })
        } else {
            queue.asyncAfter(deadline: .now() + 0.15) { [weak self] in
                self?.sendNextMJPEGFrame(conn: conn, boundary: boundary)
            }
        }
    }
}
