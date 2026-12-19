import UIKit

final class ConnectionViewController: UIViewController {
    private let discovery = StudioDiscovery()
    private let transport = StudioTransport()
    private var discovered: [StudioServer] = []
    private var isConnecting = false

    private let scrollView = UIScrollView()
    private let contentStack = UIStackView()
    private let discoveryLabel = UILabel()
    private let serversStack = UIStackView()
    private let emptyLabel = UILabel()
    private let manualField = UITextField()
    private let manualButton = UIButton(type: .system)
    private let errorLabel = UILabel()
    private let refreshButton = UIButton(type: .system)

    override var preferredStatusBarStyle: UIStatusBarStyle { .lightContent }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = StudioPalette.background
        buildView()
        configureDiscovery()
        renderRecentServers()
        discovery.start()
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        navigationController?.setNavigationBarHidden(true, animated: animated)
    }

    deinit { discovery.stop() }

    private func buildView() {
        scrollView.translatesAutoresizingMaskIntoConstraints = false
        scrollView.alwaysBounceVertical = true
        scrollView.keyboardDismissMode = .interactive
        view.addSubview(scrollView)
        NSLayoutConstraint.activate([
            scrollView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            scrollView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            scrollView.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor),
            scrollView.bottomAnchor.constraint(equalTo: view.bottomAnchor)
        ])

        contentStack.axis = .vertical
        contentStack.spacing = 18
        contentStack.translatesAutoresizingMaskIntoConstraints = false
        scrollView.addSubview(contentStack)
        NSLayoutConstraint.activate([
            contentStack.leadingAnchor.constraint(equalTo: scrollView.contentLayoutGuide.leadingAnchor, constant: 20),
            contentStack.trailingAnchor.constraint(equalTo: scrollView.contentLayoutGuide.trailingAnchor, constant: -20),
            contentStack.topAnchor.constraint(equalTo: scrollView.contentLayoutGuide.topAnchor, constant: 22),
            contentStack.bottomAnchor.constraint(equalTo: scrollView.contentLayoutGuide.bottomAnchor, constant: -28),
            contentStack.widthAnchor.constraint(equalTo: scrollView.frameLayoutGuide.widthAnchor, constant: -40)
        ])

        let header = UIStackView()
        header.axis = .horizontal
        header.alignment = .center
        header.spacing = 13

        let logo = UIView()
        logo.translatesAutoresizingMaskIntoConstraints = false
        logo.backgroundColor = StudioPalette.accent
        logo.layer.cornerRadius = 13
        logo.layer.shadowColor = StudioPalette.accent.cgColor
        logo.layer.shadowOpacity = 0.35
        logo.layer.shadowRadius = 12
        logo.layer.shadowOffset = .zero
        NSLayoutConstraint.activate([logo.widthAnchor.constraint(equalToConstant: 46), logo.heightAnchor.constraint(equalToConstant: 46)])
        let logoDot = UIView()
        logoDot.translatesAutoresizingMaskIntoConstraints = false
        logoDot.backgroundColor = StudioPalette.background
        logoDot.layer.cornerRadius = 6
        logo.addSubview(logoDot)
        NSLayoutConstraint.activate([
            logoDot.centerXAnchor.constraint(equalTo: logo.centerXAnchor),
            logoDot.centerYAnchor.constraint(equalTo: logo.centerYAnchor),
            logoDot.widthAnchor.constraint(equalToConstant: 12),
            logoDot.heightAnchor.constraint(equalToConstant: 12)
        ])
        header.addArrangedSubview(logo)

        let heading = UIStackView()
        heading.axis = .vertical
        heading.spacing = 2
        let eyebrow = UILabel()
        eyebrow.text = "DOTFUN"
        eyebrow.font = .systemFont(ofSize: 11, weight: .bold)
        eyebrow.textColor = StudioPalette.accent
        eyebrow.letterSpacing(1.4)
        let title = UILabel()
        title.text = "LED Studio Client"
        title.font = .systemFont(ofSize: 24, weight: .bold)
        title.textColor = StudioPalette.text
        heading.addArrangedSubview(eyebrow)
        heading.addArrangedSubview(title)
        header.addArrangedSubview(heading)
        header.addArrangedSubview(UIView())
        contentStack.addArrangedSubview(header)

        let intro = UILabel()
        intro.text = "Connect to a Studio on this network and take the full touch console with you."
        intro.font = .systemFont(ofSize: 15, weight: .regular)
        intro.textColor = StudioPalette.secondaryText
        intro.numberOfLines = 0
        contentStack.addArrangedSubview(intro)

        let discoveryHeader = UIStackView()
        discoveryHeader.axis = .horizontal
        discoveryHeader.alignment = .center
        let nearby = UILabel()
        nearby.text = "NEARBY STUDIOS"
        nearby.font = .systemFont(ofSize: 12, weight: .bold)
        nearby.textColor = StudioPalette.secondaryText
        nearby.letterSpacing(1.1)
        discoveryHeader.addArrangedSubview(nearby)
        discoveryHeader.addArrangedSubview(UIView())
        refreshButton.setTitle("Refresh", for: .normal)
        refreshButton.titleLabel?.font = .systemFont(ofSize: 14, weight: .semibold)
        refreshButton.setTitleColor(StudioPalette.accent, for: .normal)
        refreshButton.addTarget(self, action: #selector(refreshDiscovery), for: .touchUpInside)
        discoveryHeader.addArrangedSubview(refreshButton)
        contentStack.addArrangedSubview(discoveryHeader)

        discoveryLabel.font = .systemFont(ofSize: 13, weight: .medium)
        discoveryLabel.textColor = StudioPalette.secondaryText
        discoveryLabel.text = "Looking for nearby Studio servers"
        contentStack.addArrangedSubview(discoveryLabel)

        serversStack.axis = .vertical
        serversStack.spacing = 10
        contentStack.addArrangedSubview(serversStack)

        emptyLabel.text = "No nearby servers yet. Make sure Studio is running on the same Wi-Fi, or enter its address below."
        emptyLabel.font = .systemFont(ofSize: 14)
        emptyLabel.textColor = StudioPalette.secondaryText
        emptyLabel.numberOfLines = 0
        contentStack.addArrangedSubview(emptyLabel)

        let divider = UIView()
        divider.backgroundColor = StudioPalette.border
        divider.translatesAutoresizingMaskIntoConstraints = false
        divider.heightAnchor.constraint(equalToConstant: 1).isActive = true
        contentStack.addArrangedSubview(divider)

        let manualTitle = UILabel()
        manualTitle.text = "CONNECT BY ADDRESS"
        manualTitle.font = .systemFont(ofSize: 12, weight: .bold)
        manualTitle.textColor = StudioPalette.secondaryText
        manualTitle.letterSpacing(1.1)
        contentStack.addArrangedSubview(manualTitle)

        let inputRow = UIStackView()
        inputRow.axis = .horizontal
        inputRow.spacing = 9
        manualField.placeholder = "http://192.168.1.50:8780"
        manualField.textColor = StudioPalette.text
        manualField.tintColor = StudioPalette.accent
        manualField.font = .monospacedSystemFont(ofSize: 14, weight: .medium)
        manualField.autocapitalizationType = .none
        manualField.autocorrectionType = .no
        manualField.keyboardType = .URL
        manualField.returnKeyType = .go
        manualField.delegate = self
        manualField.backgroundColor = StudioPalette.panel
        manualField.layer.cornerRadius = 12
        manualField.layer.borderColor = StudioPalette.border.cgColor
        manualField.layer.borderWidth = 1
        manualField.leftView = UIView(frame: CGRect(x: 0, y: 0, width: 13, height: 1))
        manualField.leftViewMode = .always
        manualField.heightAnchor.constraint(equalToConstant: 48).isActive = true
        inputRow.addArrangedSubview(manualField)
        manualButton.setTitle("Connect", for: .normal)
        manualButton.setTitleColor(StudioPalette.background, for: .normal)
        manualButton.titleLabel?.font = .systemFont(ofSize: 15, weight: .bold)
        manualButton.backgroundColor = StudioPalette.accent
        manualButton.layer.cornerRadius = 12
        manualButton.contentEdgeInsets = UIEdgeInsets(top: 0, left: 15, bottom: 0, right: 15)
        manualButton.heightAnchor.constraint(equalToConstant: 48).isActive = true
        manualButton.addTarget(self, action: #selector(connectManually), for: .touchUpInside)
        inputRow.addArrangedSubview(manualButton)
        contentStack.addArrangedSubview(inputRow)

        errorLabel.font = .systemFont(ofSize: 13, weight: .medium)
        errorLabel.textColor = StudioPalette.warning
        errorLabel.numberOfLines = 0
        errorLabel.isHidden = true
        contentStack.addArrangedSubview(errorLabel)

        let footer = UILabel()
        footer.text = "No camera or microphone access is required. The Studio server does the heavy lifting."
        footer.font = .systemFont(ofSize: 12)
        footer.textColor = StudioPalette.secondaryText.withAlphaComponent(0.8)
        footer.numberOfLines = 0
        contentStack.addArrangedSubview(footer)
    }

    private func configureDiscovery() {
        discovery.onStateChanged = { [weak self] message in self?.discoveryLabel.text = message }
        discovery.onServersChanged = { [weak self] servers in
            guard let self else { return }
            self.discovered = servers
            self.renderServers()
        }
    }

    @objc private func refreshDiscovery() {
        guard !isConnecting else { return }
        errorLabel.isHidden = true
        discovered.removeAll()
        renderServers()
        discovery.stop()
        discovery.start()
    }

    private func renderServers() {
        serversStack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        emptyLabel.isHidden = !discovered.isEmpty
        for server in discovered {
            serversStack.addArrangedSubview(makeServerCard(server))
        }
    }

    private func renderRecentServers() {
        guard let recents = UserDefaults.standard.stringArray(forKey: "LEDStudioClient.recentServers") else { return }
        for raw in recents.prefix(3) {
            guard let clean = StudioURL.normalize(raw) else { continue }
            let server = StudioServer(label: URL(string: clean)?.host ?? clean, candidates: [clean], transport: "Recent")
            discovered.append(server)
        }
        renderServers()
    }

    private func makeServerCard(_ server: StudioServer) -> UIView {
        let button = UIButton(type: .system)
        button.backgroundColor = StudioPalette.panel
        button.layer.cornerRadius = 16
        button.layer.borderWidth = 1
        button.layer.borderColor = StudioPalette.border.cgColor
        button.contentHorizontalAlignment = .left
        button.contentEdgeInsets = UIEdgeInsets(top: 13, left: 15, bottom: 13, right: 13)
        button.addTarget(self, action: #selector(connectCard(_:)), for: .touchUpInside)
        button.accessibilityLabel = "Connect to \(server.label)"
        button.accessibilityHint = server.subtitle
        button.tag = discovered.firstIndex(of: server) ?? 0

        let title = UILabel()
        title.text = server.label
        title.textColor = StudioPalette.text
        title.font = .systemFont(ofSize: 17, weight: .semibold)
        let subtitle = UILabel()
        subtitle.text = "\(server.subtitle)  ·  \(server.transport)"
        subtitle.textColor = StudioPalette.secondaryText
        subtitle.font = .systemFont(ofSize: 13)
        let arrow = UILabel()
        arrow.text = "›"
        arrow.textColor = StudioPalette.accent
        arrow.font = .systemFont(ofSize: 28, weight: .light)

        let text = UIStackView(arrangedSubviews: [title, subtitle])
        text.axis = .vertical
        text.spacing = 4
        let row = UIStackView(arrangedSubviews: [text, arrow])
        row.axis = .horizontal
        row.alignment = .center
        row.spacing = 10
        row.isUserInteractionEnabled = false
        button.addSubview(row)
        row.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            row.leadingAnchor.constraint(equalTo: button.leadingAnchor, constant: 15),
            row.trailingAnchor.constraint(equalTo: button.trailingAnchor, constant: -13),
            row.topAnchor.constraint(equalTo: button.topAnchor, constant: 13),
            row.bottomAnchor.constraint(equalTo: button.bottomAnchor, constant: -13)
        ])
        return button
    }

    @objc private func connectCard(_ sender: UIButton) {
        guard sender.tag < discovered.count else { return }
        connect(discovered[sender.tag])
    }

    @objc private func connectManually() {
        manualField.resignFirstResponder()
        let raw = manualField.text ?? ""
        guard let clean = StudioURL.normalize(raw) else {
            showError("Enter a Studio address using http:// or https://. Cleartext connections are limited to private LAN addresses.")
            return
        }
        connect(StudioServer(label: URL(string: clean)?.host ?? clean, candidates: [clean], transport: "Manual"))
    }

    private func connect(_ server: StudioServer) {
        guard !isConnecting else { return }
        isConnecting = true
        setControlsEnabled(false)
        errorLabel.isHidden = true
        discoveryLabel.text = "Connecting to \(server.label)…"
        transport.probe(server) { [weak self] result in
            DispatchQueue.main.async {
                guard let self else { return }
                self.isConnecting = false
                self.setControlsEnabled(true)
                switch result {
                case .success(let probe):
                    self.saveRecent(probe.server.chosenURL)
                    let web = StudioWebViewController(server: probe.server)
                    self.navigationController?.pushViewController(web, animated: true)
                case .failure:
                    self.showError("Couldn’t reach \(server.label). Check that Studio is running and your phone is on the same trusted network.")
                }
            }
        }
    }

    private func saveRecent(_ url: String) {
        var recents = UserDefaults.standard.stringArray(forKey: "LEDStudioClient.recentServers") ?? []
        recents.removeAll { StudioURL.normalize($0) == StudioURL.normalize(url) }
        recents.insert(url, at: 0)
        UserDefaults.standard.set(Array(recents.prefix(5)), forKey: "LEDStudioClient.recentServers")
    }

    private func setControlsEnabled(_ enabled: Bool) {
        refreshButton.isEnabled = enabled
        manualButton.isEnabled = enabled
        manualField.isEnabled = enabled
        UIView.animate(withDuration: 0.2) {
            self.refreshButton.alpha = enabled ? 1 : 0.45
            self.manualButton.alpha = enabled ? 1 : 0.45
        }
    }

    private func showError(_ message: String) {
        errorLabel.text = message
        errorLabel.isHidden = false
        discoveryLabel.text = "Ready to connect"
    }
}

extension ConnectionViewController: UITextFieldDelegate {
    func textFieldShouldReturn(_ textField: UITextField) -> Bool {
        connectManually()
        return true
    }
}

private extension UILabel {
    func letterSpacing(_ value: CGFloat) {
        guard let text else { return }
        let paragraph = NSMutableParagraphStyle()
        paragraph.lineBreakMode = .byClipping
        attributedText = NSAttributedString(
            string: text,
            attributes: [.kern: value, .paragraphStyle: paragraph, .foregroundColor: textColor as Any, .font: font as Any]
        )
    }
}
