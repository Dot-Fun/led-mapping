import Foundation
import Network

final class CameraHttpServer {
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

        // Inspect X-Studio-Host header to link field remote buttons
        for line in lines.dropFirst() {
            guard let idx = line.firstIndex(of: ":") else { continue }
            let hName = line[..<idx].trimmingCharacters(in: .whitespaces)
            let hVal = line[line.index(after: idx)...].trimmingCharacters(in: .whitespaces)
            if hName.caseInsensitiveCompare("X-Studio-Host") == .orderedSame && hVal.hasPrefix("http") {
                onHostDiscovered(hVal)
            }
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

    private func sendEmpty(_ conn: NWConnection, status: Int) {
        let header = "HTTP/1.1 \(status) OK\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        conn.send(content: Data(header.utf8), completion: .contentProcessed { _ in conn.cancel() })
    }

    private func sendJSON(_ conn: NWConnection, status: Int, object: Any) {
        let body = (try? JSONSerialization.data(withJSONObject: object, options: [])) ?? Data("{}".utf8)
        let header = "HTTP/1.1 \(status) OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        var payload = Data(header.utf8)
        payload.append(body)
        conn.send(content: payload, completion: .contentProcessed { _ in conn.cancel() })
    }

    private func sendJPEG(_ conn: NWConnection, data: Data, timestampNs: UInt64, width: Int, height: Int) {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nX-Capture-Timestamp-Ns: \(timestampNs)\r\nX-Frame-Width: \(width)\r\nX-Frame-Height: \(height)\r\nContent-Length: \(data.count)\r\nConnection: close\r\n\r\n"
        var payload = Data(header.utf8)
        payload.append(data)
        conn.send(content: payload, completion: .contentProcessed { _ in conn.cancel() })
    }

    private func streamMJPEG(_ conn: NWConnection) {
        let boundary = "ledcamframe"
        let header = "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=\(boundary)\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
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
