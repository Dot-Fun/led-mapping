import Foundation
import Network

final class StudioDiscovery: NSObject, NetServiceDelegate {
    var onServersChanged: (([StudioServer]) -> Void)?
    var onStateChanged: ((String) -> Void)?

    private let browser = NWBrowser(for: .bonjour(type: "_ledmap._tcp", domain: "local."), using: .tcp)
    private var services: [String: NetService] = [:]
    private var records: [String: StudioServer] = [:]
    private var browserResults: Set<NWBrowser.Result> = []
    private var stopped = false

    func start() {
        stopped = false
        browser.stateUpdateHandler = { [weak self] state in
            let message: String
            switch state {
            case .setup: message = "Starting network discovery…"
            case .ready: message = "Looking for nearby Studio servers"
            case .failed(let error): message = "Network discovery paused (\(error.localizedDescription))"
            case .cancelled: message = "Discovery stopped"
            case .waiting(let error): message = "Waiting for local network (\(error.localizedDescription))"
            @unknown default: message = "Looking for nearby Studio servers"
            }
            DispatchQueue.main.async { self?.onStateChanged?(message) }
        }
        browser.browseResultsChangedHandler = { [weak self] results, _ in
            self?.handle(results)
        }
        browser.start(queue: .main)
    }

    func stop() {
        stopped = true
        browser.cancel()
        services.values.forEach {
            $0.stop()
            $0.remove(from: .main, forMode: .default)
        }
        services.removeAll()
    }

    private func handle(_ results: Set<NWBrowser.Result>) {
        guard !stopped else { return }
        browserResults = results
        let resultKeys = Set(results.compactMap { serviceParts(from: $0.endpoint)?.key })
        for key in Array(services.keys) where !resultKeys.contains(key) {
            services[key]?.stop()
            services.removeValue(forKey: key)
            records.removeValue(forKey: key)
        }
        for result in results {
            guard let parts = serviceParts(from: result.endpoint) else { continue }
            if services[parts.key] == nil {
                let service = NetService(domain: "local.", type: "_ledmap._tcp.", name: parts.name)
                service.delegate = self
                services[parts.key] = service
                service.schedule(in: .main, forMode: .default)
                service.resolve(withTimeout: 2.0)
            }
        }
        publish()
    }

    private func serviceParts(from endpoint: NWEndpoint) -> (name: String, key: String)? {
        let description = String(describing: endpoint)
        let prefix = "service:"
        let suffix = "._ledmap._tcp.local."
        guard description.hasPrefix(prefix), description.hasSuffix(suffix) else { return nil }
        let start = description.index(description.startIndex, offsetBy: prefix.count)
        let end = description.index(description.endIndex, offsetBy: -suffix.count)
        let name = String(description[start..<end])
        guard !name.isEmpty else { return nil }
        return (name, name.lowercased())
    }

    func netServiceDidResolveAddress(_ sender: NetService) {
        let values = Self.txtValues(sender.txtRecordData())
        let host = (values["host"] ?? sender.hostName ?? sender.name)
            .trimmingCharacters(in: CharacterSet(charactersIn: "."))
        var candidates: [String] = []
        for key in ["url", "lan_url"] {
            if let value = values[key], let clean = StudioURL.normalize(value), !candidates.contains(clean) {
                candidates.append(clean)
            }
        }
        if candidates.isEmpty, sender.port > 0 {
            let scheme = sender.port == 443 ? "https" : "http"
            let suffix = sender.port == 80 || sender.port == 443 ? "" : ":\(sender.port)"
            if let clean = StudioURL.normalize("\(scheme)://\(host)\(suffix)") { candidates.append(clean) }
        }
        guard !candidates.isEmpty else { return }
        let key = sender.name.lowercased()
        records[key] = StudioServer(
            label: host,
            project: values["project"] ?? "",
            candidates: candidates,
            bootID: values["boot_id"] ?? "",
            transport: "Wi-Fi"
        )
        publish()
    }

    func netService(_ sender: NetService, didNotResolve errorDict: [String: NSNumber]) {
        let key = sender.name.lowercased()
        records.removeValue(forKey: key)
        publish()
    }

    private func publish() {
        // Bonjour can expose the same Studio through multiple service names. Keep one row per
        // advertised boot ID when available, otherwise one row per normalized URL.
        var merged: [String: StudioServer] = [:]
        for record in records.values {
            let key = record.bootID.isEmpty ? (record.candidates.first ?? record.id) : record.bootID
            if var existing = merged[key] {
                for candidate in record.candidates where !existing.candidates.contains(candidate) {
                    existing.candidates.append(candidate)
                }
                if existing.project.isEmpty { existing.project = record.project }
                merged[key] = existing
            } else {
                merged[key] = record
            }
        }
        let sorted = merged.values.sorted {
            ($0.project.isEmpty ? $0.label : $0.project).localizedCaseInsensitiveCompare($1.project.isEmpty ? $1.label : $1.project) == .orderedAscending
        }
        DispatchQueue.main.async { [weak self] in self?.onServersChanged?(sorted) }
    }

    private static func txtValues(_ data: Data?) -> [String: String] {
        guard let data else { return [:] }
        let dictionary = NetService.dictionary(fromTXTRecord: data)
        var values: [String: String] = [:]
        for (key, value) in dictionary {
            if let text = String(data: value, encoding: .utf8), !text.isEmpty { values[key.lowercased()] = text }
        }
        return values
    }
}
