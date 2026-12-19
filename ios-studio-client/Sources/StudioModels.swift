import Foundation
import UIKit

enum StudioPalette {
    static let background = UIColor(red: 0.035, green: 0.043, blue: 0.060, alpha: 1)
    static let panel = UIColor(red: 0.075, green: 0.090, blue: 0.120, alpha: 1)
    static let panelRaised = UIColor(red: 0.105, green: 0.125, blue: 0.165, alpha: 1)
    static let border = UIColor(red: 0.18, green: 0.21, blue: 0.27, alpha: 1)
    static let text = UIColor(red: 0.94, green: 0.96, blue: 0.99, alpha: 1)
    static let secondaryText = UIColor(red: 0.58, green: 0.64, blue: 0.73, alpha: 1)
    static let accent = UIColor(red: 0.35, green: 0.93, blue: 0.81, alpha: 1)
    static let accentBlue = UIColor(red: 0.36, green: 0.66, blue: 1.0, alpha: 1)
    static let warning = UIColor(red: 1.0, green: 0.70, blue: 0.35, alpha: 1)
    static let danger = UIColor(red: 1.0, green: 0.38, blue: 0.42, alpha: 1)
}

struct StudioStatus: Hashable {
    let bootID: String
    let busy: Bool
    let stage: String
    let task: String
    let simulationMode: Bool

    init?(data: Data) {
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let bootID = json["server_boot_id"] as? String,
              !bootID.isEmpty else { return nil }
        self.bootID = bootID
        self.busy = json["busy"] as? Bool ?? false
        self.stage = json["stage"] as? String ?? ""
        self.task = json["task"] as? String ?? ""
        self.simulationMode = json["simulation_mode"] as? Bool ?? false
    }
}

struct StudioServer: Hashable {
    let id: String
    var label: String
    var project: String
    var candidates: [String]
    var chosenURL: String
    var bootID: String
    var transport: String
    var online: Bool
    var status: StudioStatus?

    init(
        label: String,
        project: String = "",
        candidates: [String],
        bootID: String = "",
        transport: String = "Wi-Fi",
        online: Bool = false,
        status: StudioStatus? = nil
    ) {
        let cleanCandidates = candidates.compactMap { StudioURL.normalize($0) }
        self.id = bootID.isEmpty ? (cleanCandidates.first ?? label).lowercased() : bootID
        self.label = label.isEmpty ? (URL(string: cleanCandidates.first ?? "")?.host ?? "Studio") : label
        self.project = project
        self.candidates = cleanCandidates
        self.chosenURL = cleanCandidates.first ?? ""
        self.bootID = bootID
        self.transport = transport
        self.online = online
        self.status = status
    }

    var subtitle: String {
        if !project.isEmpty { return project }
        if let host = URL(string: chosenURL)?.host { return host }
        return chosenURL
    }
}

enum StudioURL {
    static func normalize(_ raw: String) -> String? {
        var value = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !value.isEmpty else { return nil }
        if !value.contains("://") { value = "http://\(value)" }
        guard let components = URLComponents(string: value),
              let scheme = components.scheme?.lowercased(),
              (scheme == "http" || scheme == "https"),
              let host = components.host, !host.isEmpty,
              components.user == nil,
              components.password == nil,
              components.query == nil,
              components.fragment == nil,
              components.path.isEmpty || components.path == "/" else { return nil }
        if let port = components.port, !(1...65_535).contains(port) { return nil }
        if scheme == "http" && !isPrivateLANHost(host) { return nil }
        var clean = components
        clean.path = ""
        clean.query = nil
        clean.fragment = nil
        return clean.url?.absoluteString.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
    }

    static func statusURL(for baseURL: String) -> URL? {
        guard let clean = normalize(baseURL), var components = URLComponents(string: clean) else { return nil }
        components.path = "/api/status"
        return components.url
    }

    static func touchURL(for baseURL: String) -> URL? {
        guard let clean = normalize(baseURL), var components = URLComponents(string: clean) else { return nil }
        components.path = "/"
        var query = components.queryItems ?? []
        query.append(URLQueryItem(name: "touch", value: "1"))
        query.append(URLQueryItem(name: "client", value: "1"))
        components.queryItems = query
        return components.url
    }

    static func isPrivateLANHost(_ rawHost: String) -> Bool {
        let host = rawHost.trimmingCharacters(in: CharacterSet(charactersIn: "[] \t\r\n.")).lowercased()
        guard !host.isEmpty else { return false }
        if host == "localhost" || host == "::1" || host.hasSuffix(".local") { return true }
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return false }
        var octets: [Int] = []
        for part in parts {
            guard !part.isEmpty, let value = Int(part), (0...255).contains(value) else { return false }
            octets.append(value)
        }
        let first = octets[0], second = octets[1]
        if first == 127 || first == 10 { return true }
        if first == 192 && second == 168 { return true }
        if first == 172 && (16...31).contains(second) { return true }
        if first == 100 && (64...127).contains(second) { return true }
        return false
    }
}
