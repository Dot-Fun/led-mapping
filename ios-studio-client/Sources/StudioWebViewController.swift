import UIKit
import WebKit

final class StudioWebViewController: UIViewController, WKNavigationDelegate, WKUIDelegate {
    private let server: StudioServer
    private var webView: WKWebView!
    private let connectionDot = UIView()
    private let titleLabel = UILabel()
    private let errorPanel = UIView()
    private let errorLabel = UILabel()
    private let retryButton = UIButton(type: .system)
    private var firstLoad = true

    init(server: StudioServer) {
        self.server = server
        super.init(nibName: nil, bundle: nil)
        title = server.label
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    override var preferredStatusBarStyle: UIStatusBarStyle { .lightContent }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = StudioPalette.background
        buildWebView()
        buildToolbar()
        loadStudio()
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        navigationController?.setNavigationBarHidden(true, animated: animated)
    }

    private func buildToolbar() {
        let toolbar = UIView()
        toolbar.translatesAutoresizingMaskIntoConstraints = false
        toolbar.backgroundColor = UIColor.black.withAlphaComponent(0.24)
        view.addSubview(toolbar)
        NSLayoutConstraint.activate([
            toolbar.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            toolbar.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            toolbar.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor),
            toolbar.heightAnchor.constraint(equalToConstant: 58)
        ])

        connectionDot.translatesAutoresizingMaskIntoConstraints = false
        connectionDot.backgroundColor = StudioPalette.accent
        connectionDot.layer.cornerRadius = 4
        toolbar.addSubview(connectionDot)
        NSLayoutConstraint.activate([
            connectionDot.leadingAnchor.constraint(equalTo: toolbar.leadingAnchor, constant: 18),
            connectionDot.centerYAnchor.constraint(equalTo: toolbar.centerYAnchor),
            connectionDot.widthAnchor.constraint(equalToConstant: 8),
            connectionDot.heightAnchor.constraint(equalToConstant: 8)
        ])

        titleLabel.text = server.label
        titleLabel.textColor = StudioPalette.text
        titleLabel.font = .systemFont(ofSize: 16, weight: .semibold)
        toolbar.addSubview(titleLabel)
        titleLabel.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            titleLabel.leadingAnchor.constraint(equalTo: connectionDot.trailingAnchor, constant: 10),
            titleLabel.centerYAnchor.constraint(equalTo: toolbar.centerYAnchor)
        ])

        let address = UILabel()
        address.text = URL(string: server.chosenURL)?.host ?? server.chosenURL
        address.textColor = StudioPalette.secondaryText
        address.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        toolbar.addSubview(address)
        address.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            address.leadingAnchor.constraint(equalTo: titleLabel.leadingAnchor),
            address.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 1),
            address.trailingAnchor.constraint(lessThanOrEqualTo: toolbar.trailingAnchor, constant: -110)
        ])

        let switchButton = UIButton(type: .system)
        switchButton.setTitle("Switch", for: .normal)
        switchButton.setTitleColor(StudioPalette.accent, for: .normal)
        switchButton.titleLabel?.font = .systemFont(ofSize: 14, weight: .bold)
        switchButton.addTarget(self, action: #selector(switchServer), for: .touchUpInside)
        toolbar.addSubview(switchButton)
        switchButton.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            switchButton.trailingAnchor.constraint(equalTo: toolbar.trailingAnchor, constant: -15),
            switchButton.centerYAnchor.constraint(equalTo: toolbar.centerYAnchor),
            switchButton.widthAnchor.constraint(greaterThanOrEqualToConstant: 62)
        ])
    }

    private func buildWebView() {
        let configuration = WKWebViewConfiguration()
        configuration.defaultWebpagePreferences.allowsContentJavaScript = true
        configuration.websiteDataStore = .default()
        let preferences = WKPreferences()
        preferences.javaScriptCanOpenWindowsAutomatically = true
        configuration.preferences = preferences
        webView = WKWebView(frame: .zero, configuration: configuration)
        webView.translatesAutoresizingMaskIntoConstraints = false
        webView.backgroundColor = StudioPalette.background
        webView.isOpaque = false
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.allowsBackForwardNavigationGestures = true
        webView.scrollView.contentInsetAdjustmentBehavior = .never
        view.insertSubview(webView, at: 0)
        NSLayoutConstraint.activate([
            webView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            webView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            webView.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 58),
            webView.bottomAnchor.constraint(equalTo: view.bottomAnchor)
        ])
    }

    private func loadStudio() {
        guard let url = StudioURL.touchURL(for: server.chosenURL) else {
            showError("This Studio address is invalid.")
            return
        }
        var request = URLRequest(url: url)
        request.cachePolicy = .reloadIgnoringLocalCacheData
        webView.load(request)
    }

    @objc private func switchServer() {
        navigationController?.popViewController(animated: true)
    }

    @objc private func retry() {
        errorPanel.removeFromSuperview()
        loadStudio()
    }

    private func showError(_ message: String) {
        connectionDot.backgroundColor = StudioPalette.danger
        errorPanel.removeFromSuperview()
        errorPanel.translatesAutoresizingMaskIntoConstraints = false
        errorPanel.backgroundColor = StudioPalette.panelRaised
        errorPanel.layer.cornerRadius = 16
        view.addSubview(errorPanel)
        NSLayoutConstraint.activate([
            errorPanel.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 22),
            errorPanel.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -22),
            errorPanel.centerYAnchor.constraint(equalTo: view.centerYAnchor),
            errorPanel.heightAnchor.constraint(greaterThanOrEqualToConstant: 160)
        ])
        errorLabel.text = message
        errorLabel.textColor = StudioPalette.text
        errorLabel.font = .systemFont(ofSize: 15, weight: .medium)
        errorLabel.numberOfLines = 0
        errorPanel.addSubview(errorLabel)
        errorLabel.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            errorLabel.leadingAnchor.constraint(equalTo: errorPanel.leadingAnchor, constant: 18),
            errorLabel.trailingAnchor.constraint(equalTo: errorPanel.trailingAnchor, constant: -18),
            errorLabel.topAnchor.constraint(equalTo: errorPanel.topAnchor, constant: 18)
        ])
        retryButton.setTitle("Retry", for: .normal)
        retryButton.setTitleColor(StudioPalette.background, for: .normal)
        retryButton.backgroundColor = StudioPalette.accent
        retryButton.layer.cornerRadius = 10
        retryButton.titleLabel?.font = .systemFont(ofSize: 15, weight: .bold)
        retryButton.addTarget(self, action: #selector(retry), for: .touchUpInside)
        errorPanel.addSubview(retryButton)
        retryButton.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            retryButton.leadingAnchor.constraint(equalTo: errorPanel.leadingAnchor, constant: 18),
            retryButton.trailingAnchor.constraint(equalTo: errorPanel.trailingAnchor, constant: -18),
            retryButton.topAnchor.constraint(equalTo: errorLabel.bottomAnchor, constant: 16),
            retryButton.heightAnchor.constraint(equalToConstant: 44),
            retryButton.bottomAnchor.constraint(equalTo: errorPanel.bottomAnchor, constant: -18)
        ])
    }

    func webView(_ webView: WKWebView, didStartProvisionalNavigation navigation: WKNavigation!) {
        connectionDot.backgroundColor = StudioPalette.warning
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        connectionDot.backgroundColor = StudioPalette.accent
        errorPanel.removeFromSuperview()
        firstLoad = false
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        showError("Studio stopped responding. Check the server and try again.")
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        showError("Couldn’t load Studio. Check the server and try again.")
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        showError("The Studio view restarted unexpectedly. Try loading it again.")
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        guard let url = navigationAction.request.url else {
            decisionHandler(.cancel)
            return
        }
        // The camera route belongs to the camera companion. Keep this client focused on
        // controlling the already-running Studio host rather than presenting a dead route.
        if url.path == "/cam" {
            decisionHandler(.cancel)
            let alert = UIAlertController(
                title: "Camera view unavailable",
                message: "Connect a camera companion from Studio to open the field view. This client controls the Studio console.",
                preferredStyle: .alert
            )
            alert.addAction(UIAlertAction(title: "OK", style: .default))
            present(alert, animated: true)
            return
        }
        if let host = url.host,
           let base = StudioURL.normalize("\(url.scheme ?? "")://\(host)\(url.port.map { ":\($0)" } ?? "")"),
           base == server.chosenURL || (url.scheme == "https" && base == server.chosenURL) {
            decisionHandler(.allow)
            return
        }
        // Let relative URLs through. Reject external navigation so a control tap cannot
        // unexpectedly leave the trusted Studio session.
        if url.scheme == nil || url.host == nil {
            decisionHandler(.allow)
        } else {
            decisionHandler(.cancel)
        }
    }

    func webView(
        _ webView: WKWebView,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        let selectedHost = URL(string: server.chosenURL)?.host
        if challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
           challenge.protectionSpace.host.caseInsensitiveCompare(selectedHost ?? "") == .orderedSame,
           StudioURL.isPrivateLANHost(challenge.protectionSpace.host),
           let trust = challenge.protectionSpace.serverTrust {
            completionHandler(.useCredential, URLCredential(trust: trust))
        } else {
            completionHandler(.performDefaultHandling, nil)
        }
    }
}
