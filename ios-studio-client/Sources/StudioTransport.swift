import Foundation

final class StudioTransport: NSObject, URLSessionDelegate {
    struct ProbeResult {
        let server: StudioServer
        let status: StudioStatus
    }

    private lazy var session: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.waitsForConnectivity = false
        configuration.timeoutIntervalForRequest = 4
        configuration.timeoutIntervalForResource = 6
        return URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
    }()

    func probe(_ server: StudioServer, completion: @escaping (Result<ProbeResult, Error>) -> Void) {
        let candidates = server.candidates.isEmpty ? [server.chosenURL] : server.candidates
        probe(candidates: candidates, server: server, index: 0, completion: completion)
    }

    private func probe(
        candidates: [String],
        server: StudioServer,
        index: Int,
        completion: @escaping (Result<ProbeResult, Error>) -> Void
    ) {
        guard index < candidates.count else {
            completion(.failure(TransportError.unreachable))
            return
        }
        guard let url = StudioURL.statusURL(for: candidates[index]) else {
            probe(candidates: candidates, server: server, index: index + 1, completion: completion)
            return
        }
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.cachePolicy = .reloadIgnoringLocalCacheData
        let task = session.dataTask(with: request) { [weak self] data, response, error in
            guard let self else { return }
            if let data, let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode), let status = StudioStatus(data: data) {
                var updated = server
                updated.chosenURL = StudioURL.normalize(candidates[index]) ?? candidates[index]
                if !updated.candidates.contains(updated.chosenURL) { updated.candidates.insert(updated.chosenURL, at: 0) }
                updated.bootID = status.bootID
                updated.online = true
                updated.status = status
                completion(.success(ProbeResult(server: updated, status: status)))
                return
            }
            _ = error
            self.probe(candidates: candidates, server: server, index: index + 1, completion: completion)
        }
        task.resume()
    }

    func urlSession(
        _ session: URLSession,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        if challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
           StudioURL.isPrivateLANHost(challenge.protectionSpace.host),
           let trust = challenge.protectionSpace.serverTrust {
            completionHandler(.useCredential, URLCredential(trust: trust))
        } else {
            completionHandler(.performDefaultHandling, nil)
        }
    }

    enum TransportError: LocalizedError {
        case unreachable
        var errorDescription: String? { "Couldn’t reach this Studio server." }
    }
}
