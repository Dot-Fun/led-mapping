import CryptoKit
import Foundation
import Security

/// Metadata for an open Studio window tracked in most-recently-active order.
struct WindowRecord: Equatable {
    let id: UUID
    var serverURL: String
}

/// Pure-Foundation MRU registry tracking open Studio windows and last-used server URL.
///
/// Decoupled from AppKit so Dock-reopen target selection and `⌘N` server resolution
/// can be verified deterministically in headless Swift tests.
final class WindowHistory {
    private(set) var orderedRecords: [WindowRecord] = []
    private(set) var lastUsedServerURL: String?

    var count: Int {
        orderedRecords.count
    }

    static func normalizeServerURL(_ raw: String) -> String {
        var clean = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while clean.hasSuffix("/") {
            clean.removeLast()
        }
        return clean
    }

    /// One spelling per host: no brackets, spaces or trailing dot, lowercase. The LAN check and the key pin share it.
    static func canonicalHost(_ rawHost: String) -> String {
        rawHost
            .trimmingCharacters(in: CharacterSet(charactersIn: "[] \t\r\n."))
            .lowercased()
    }

    /// Returns true only for loopback, `.local`, RFC1918 LAN, or Tailscale CGNAT (`100.64.0.0/10`) hosts
    /// where Studio's self-signed `:8443` sidecar certificate is expected.
    static func isPrivateLANHost(_ rawHost: String) -> Bool {
        let host = canonicalHost(rawHost)
        guard !host.isEmpty else { return false }
        if host == "localhost" || host == "::1" || host.hasSuffix(".local") {
            return true
        }
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return false }
        var octets: [Int] = []
        octets.reserveCapacity(4)
        for p in parts {
            guard !p.isEmpty, let v = Int(p), v >= 0, v <= 255 else { return false }
            octets.append(v)
        }
        let a = octets[0], b = octets[1]
        if a == 127 || a == 10 { return true }
        if a == 192 && b == 168 { return true }
        if a == 172 && (16...31).contains(b) { return true }
        if a == 100 && (64...127).contains(b) { return true }
        return false
    }

    /// Registers a newly created window at the head of MRU order.
    func register(id: UUID, serverURL: String) {
        let normalized = Self.normalizeServerURL(serverURL)
        orderedRecords.removeAll { $0.id == id }
        orderedRecords.insert(WindowRecord(id: id, serverURL: normalized), at: 0)
        if !normalized.isEmpty {
            lastUsedServerURL = normalized
        }
    }

    /// Promotes an existing window to the head of MRU order when focused or activated.
    func markActive(id: UUID) {
        guard let idx = orderedRecords.firstIndex(where: { $0.id == id }) else {
            return
        }
        let rec = orderedRecords.remove(at: idx)
        orderedRecords.insert(rec, at: 0)
        if !rec.serverURL.isEmpty {
            lastUsedServerURL = rec.serverURL
        }
    }

    /// Updates a window's server URL (e.g. after Switch Server) while preserving MRU position.
    func updateServerURL(id: UUID, serverURL: String) {
        let normalized = Self.normalizeServerURL(serverURL)
        guard let idx = orderedRecords.firstIndex(where: { $0.id == id }) else {
            if !normalized.isEmpty {
                lastUsedServerURL = normalized
            }
            return
        }
        orderedRecords[idx].serverURL = normalized
        if idx == 0 || lastUsedServerURL == nil {
            if !normalized.isEmpty {
                lastUsedServerURL = normalized
            }
        }
    }

    /// Removes a closed window from open MRU records while retaining `lastUsedServerURL`.
    func unregister(id: UUID) {
        orderedRecords.removeAll { $0.id == id }
    }

    /// Returns the window ID to focus on Dock click / reopen, or `nil` when 0 windows remain.
    func reopenTargetID() -> UUID? {
        orderedRecords.first?.id
    }

    func serverURL(for id: UUID) -> String? {
        orderedRecords.first(where: { $0.id == id })?.serverURL
    }

    /// Resolves the target server URL for `⌘N` (active window -> MRU window -> last closed URL).
    func newWindowServerURL(preferredActiveID: UUID? = nil) -> String? {
        if let activeID = preferredActiveID,
           let url = orderedRecords.first(where: { $0.id == activeID })?.serverURL,
           !url.isEmpty {
            return url
        }
        if let topURL = orderedRecords.first?.serverURL, !topURL.isEmpty {
            return topURL
        }
        if let lastURL = lastUsedServerURL, !lastURL.isEmpty {
            return lastURL
        }
        return nil
    }
}

/// Trust-on-first-use pin of Studio's self-signed LAN key, stored per `host:port`.
///
/// shortcut: the first connection to a server trusts the key it presents, add a
/// fingerprint check through a trusted channel if first contact must be safe too.
enum LANKeyPin {
    enum Verdict: Equatable {
        case firstUse, match, changed
    }

    static let defaultsKey = "LEDMapPinnedLANKeys"

    static func verdict(pinned: String?, presented: String) -> Verdict {
        guard let pinned, !pinned.isEmpty else { return .firstUse }
        return pinned == presented ? .match : .changed
    }

    static func slot(host: String, port: Int) -> String {
        "\(WindowHistory.canonicalHost(host)):\(port)"
    }

    /// SHA-256 hex of the leaf public key. Studio keeps its key when it reissues the certificate for new LAN addresses.
    static func keyHash(_ trust: SecTrust) -> String? {
        guard let leaf = (SecTrustCopyCertificateChain(trust) as? [SecCertificate])?.first,
              let key = SecCertificateCopyKey(leaf),
              let data = SecKeyCopyExternalRepresentation(key, nil) as Data? else { return nil }
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func pinned(slot: String) -> String? {
        (UserDefaults.standard.dictionary(forKey: defaultsKey) as? [String: String])?[slot]
    }

    static func store(_ hash: String, slot: String) {
        var pins = (UserDefaults.standard.dictionary(forKey: defaultsKey) as? [String: String]) ?? [:]
        pins[slot] = hash
        UserDefaults.standard.set(pins, forKey: defaultsKey)
    }
}
