import Foundation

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
