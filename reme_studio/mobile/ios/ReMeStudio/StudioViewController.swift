import CoreLocation
import os
import UIKit
import WebKit

final class StudioViewController: UIViewController, WKNavigationDelegate, WKUIDelegate, UIGestureRecognizerDelegate {
    private static let bridgeName = "remeStudio"
    private static let log = Logger(subsystem: "io.agentscope.reme.studio", category: "web")
    private let settingsStore = StudioSettings()
    private let location = StudioLocation()
    private static let settingsQueue = DispatchQueue(label: "io.agentscope.reme.studio.settings", qos: .userInitiated)
    private static let pageURL = URL(string: "\(StudioAssets.origin)/index.html")!

    private var assets: StudioAssets?
    private var assetsReady = false
    private var webView: WKWebView!
    private var failure: UIStackView?
    private var darkStatusBar = false
    private var keyboardVisible = false
    private let requests = StudioRequests()
    private let backEdge = UIScreenEdgePanGestureRecognizer()
    private var backState = "unavailable"
    private var backRevision = 0
    private var gestureRevision: Int?
    private var backPreview: UIView?
    private var committingBack = false

    override var preferredStatusBarStyle: UIStatusBarStyle {
        darkStatusBar ? .lightContent : .darkContent
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        let configuration = WKWebViewConfiguration()
        configuration.mediaTypesRequiringUserActionForPlayback = []
        configuration.userContentController.addScriptMessageHandler(
            StudioBridge(controller: self), contentWorld: .page, name: Self.bridgeName
        )
        webView = WKWebView(frame: .zero, configuration: configuration)
        applyTheme(dark: traitCollection.userInterfaceStyle == .dark)
        webView.navigationDelegate = self
        webView.uiDelegate = self
        #if DEBUG
        webView.isInspectable = true
        #endif
        webView.scrollView.contentInsetAdjustmentBehavior = .never
        webView.scrollView.bounces = false
        webView.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(webView)
        backEdge.edges = .left
        backEdge.delegate = self
        backEdge.addTarget(self, action: #selector(handleBackEdge(_:)))
        webView.addGestureRecognizer(backEdge)
        webView.scrollView.panGestureRecognizer.require(toFail: backEdge)
        let area = view.safeAreaLayoutGuide
        NSLayoutConstraint.activate([
            webView.topAnchor.constraint(equalTo: area.topAnchor),
            webView.bottomAnchor.constraint(lessThanOrEqualTo: area.bottomAnchor),
            webView.bottomAnchor.constraint(lessThanOrEqualTo: view.keyboardLayoutGuide.topAnchor),
            webView.leadingAnchor.constraint(equalTo: area.leadingAnchor),
            webView.trailingAnchor.constraint(equalTo: area.trailingAnchor),
        ])
        let bottom = webView.bottomAnchor.constraint(equalTo: area.bottomAnchor)
        bottom.priority = .defaultHigh
        bottom.isActive = true
        NotificationCenter.default.addObserver(
            self, selector: #selector(suspendRecording), name: UIApplication.didEnterBackgroundNotification, object: nil
        )
        for name in [UIResponder.keyboardWillShowNotification, UIResponder.keyboardWillHideNotification] {
            NotificationCenter.default.addObserver(self, selector: #selector(keyboardChanged), name: name, object: nil)
        }
        loadStudio()
    }

    func gestureRecognizerShouldBegin(_ gestureRecognizer: UIGestureRecognizer) -> Bool {
        guard gestureRecognizer === backEdge, !committingBack, !webView.isHidden,
              presentedViewController == nil,
              keyboardVisible || backState == "page" || backState == "layer" else { return false }
        let velocity = backEdge.velocity(in: view)
        return velocity.x > abs(velocity.y)
    }

    @objc private func handleBackEdge(_ gesture: UIScreenEdgePanGestureRecognizer) {
        let width = max(webView.bounds.width, 1)
        let distance = min(width, max(0, gesture.translation(in: view).x))
        switch gesture.state {
        case .began:
            gestureRevision = backRevision
            if backState == "page", !keyboardVisible, !UIAccessibility.isReduceMotionEnabled,
               let preview = webView.snapshotView(afterScreenUpdates: false) {
                preview.frame = webView.frame
                preview.isUserInteractionEnabled = false
                preview.accessibilityElementsHidden = true
                view.addSubview(preview)
                backPreview = preview
                webView.alpha = 0.01
            }
        case .changed:
            backPreview?.transform = CGAffineTransform(translationX: distance, y: 0)
        case .ended:
            let velocity = gesture.velocity(in: view).x
            guard let revision = gestureRevision, revision == backRevision,
                  distance >= width * 0.35 || (distance > 12 && velocity > 650) else {
                finishBackPreview(committed: false)
                return
            }
            if keyboardVisible {
                view.endEditing(true)
                finishBackPreview(committed: false)
                return
            }
            committingBack = true
            webView.evaluateJavaScript("window.remeBack?.commit('ios', \(revision))") { [weak self] result, _ in
                self?.finishBackPreview(committed: result as? String == "handled")
            }
        case .cancelled, .failed:
            finishBackPreview(committed: false)
        default: break
        }
    }

    private func finishBackPreview(committed: Bool) {
        gestureRevision = nil
        guard let preview = backPreview else {
            committingBack = false
            return
        }
        committingBack = true
        if committed { webView.alpha = 1 }
        let target = committed ? CGAffineTransform(translationX: webView.bounds.width, y: 0) : .identity
        UIView.animate(withDuration: 0.18, delay: 0, options: [.beginFromCurrentState, .curveEaseOut]) {
            preview.transform = target
        } completion: { [weak self] _ in
            preview.removeFromSuperview()
            self?.webView.alpha = 1
            self?.backPreview = nil
            self?.committingBack = false
        }
    }

    private func applyTheme(dark: Bool) {
        let traits = UITraitCollection(userInterfaceStyle: dark ? .dark : .light)
        let surface = UIColor(named: "StudioSurface", in: .main, compatibleWith: traits)?.resolvedColor(with: traits)
            ?? .systemBackground
        darkStatusBar = dark
        view.backgroundColor = surface
        webView.underPageBackgroundColor = surface
        setNeedsStatusBarAppearanceUpdate()
    }

    @objc private func suspendRecording() {
        location.cancel()
        webView.setMicrophoneCaptureState(.none, completionHandler: nil)
    }

    @objc private func keyboardChanged(_ notification: Notification) {
        keyboardVisible = notification.name == UIResponder.keyboardWillShowNotification
        publishKeyboardState()
    }

    private func publishKeyboardState() {
        webView.evaluateJavaScript("document.documentElement.dataset.keyboard = '\(keyboardVisible)'")
    }

    @objc private func loadStudio() {
        backState = "unavailable"
        failure?.removeFromSuperview()
        failure = nil
        if assetsReady {
            loadPage()
            return
        }
        let root = Bundle.main.bundleURL.appendingPathComponent("Studio", isDirectory: true)
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("index.html").path) else {
            showFailure("The bundled Studio page is missing.")
            return
        }
        do {
            let server = try StudioAssets(root: root)
            assets = server
            server.start { [weak self] state in
                guard let self else { return }
                switch state {
                case .ready:
                    self.assetsReady = true
                    self.loadPage()
                case .waiting(let error), .failed(let error):
                    self.assetsReady = false
                    self.assets = nil
                    Self.log.error("Studio listener failed: \(error.localizedDescription, privacy: .public)")
                    self.showFailure("Could not start the bundled Studio page.")
                default: break
                }
            }
        } catch {
            Self.log.error("Studio listener failed: \(error.localizedDescription, privacy: .public)")
            showFailure("Could not start the bundled Studio page.")
        }
    }

    private func loadPage() {
        requests.cancelAll()
        webView.load(URLRequest(url: Self.pageURL))
    }

    private func showFailure(_ message: String) {
        backState = "unavailable"
        gestureRevision = nil
        failure?.removeFromSuperview()
        let label = UILabel()
        label.text = message
        label.numberOfLines = 0
        label.textAlignment = .center
        let retry = UIButton(type: .system)
        retry.setTitle("Retry", for: .normal)
        retry.addTarget(self, action: #selector(loadStudio), for: .touchUpInside)
        let content = UIStackView(arrangedSubviews: [label, retry])
        content.axis = .vertical
        content.spacing = 12
        content.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(content)
        NSLayoutConstraint.activate([
            content.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            content.centerYAnchor.constraint(equalTo: view.centerYAnchor),
            content.widthAnchor.constraint(lessThanOrEqualTo: view.safeAreaLayoutGuide.widthAnchor, constant: -32),
        ])
        failure = content
        webView.isHidden = true
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        webView.isHidden = false
        publishKeyboardState()
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        if (error as NSError).code == NSURLErrorCancelled { return }
        Self.log.error("Studio page failed: \(error.localizedDescription, privacy: .public)")
        showFailure("Could not load the bundled Studio page.")
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        requests.cancelAll()
        showFailure("The Studio page closed unexpectedly.")
    }

    func webView(
        _ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        let url = navigationAction.request.url
        if navigationAction.targetFrame?.isMainFrame == true, url == Self.pageURL {
            decisionHandler(.allow)
            return
        }
        if navigationAction.navigationType == .linkActivated,
           isStudioFrame(navigationAction.sourceFrame), let url,
           Self.validWebURL(url) {
            UIApplication.shared.open(url)
        }
        decisionHandler(.cancel)
    }

    func webView(
        _ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
        initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
        decisionHandler: @escaping (WKPermissionDecision) -> Void
    ) {
        decisionHandler(type == .microphone && isStudioFrame(frame) && Self.isStudioOrigin(origin) ? .prompt : .deny)
    }

    private static func isStudioOrigin(_ origin: WKSecurityOrigin) -> Bool {
        origin.protocol == "http" && origin.host == StudioAssets.host && origin.port == Int(StudioAssets.port)
    }

    private func isStudioFrame(_ frame: WKFrameInfo) -> Bool {
        assetsReady && frame.isMainFrame && Self.isStudioOrigin(frame.securityOrigin)
    }

    private static func validWebURL(_ url: URL) -> Bool {
        ["http", "https"].contains(url.scheme?.lowercased() ?? "") &&
            url.host?.isEmpty == false && url.user == nil && url.password == nil
    }

    fileprivate func handle(_ message: WKScriptMessage, reply: @escaping (Any?, String?) -> Void) {
        func complete(_ success: Bool) {
            reply(["success": success], nil)
        }
        guard message.webView === webView, isStudioFrame(message.frameInfo),
              let payload = message.body as? [String: Any], let action = payload["action"] as? String else {
            complete(false)
            return
        }
        let value = payload["value"] as? String
        let id = payload["id"] as? Int
        switch action {
        case "location.sample":
            location.request(prompt: payload["prompt"] as? Bool == true) { reply($0, nil) }
        case "location.cancel":
            location.cancel()
            complete(true)
        case "settings.read", "settings.replace", "settings.seal", "settings.open":
            Self.settingsQueue.async { [settingsStore] in
                let result = (try? settingsStore.handle(action, payload)) ?? ["success": false]
                DispatchQueue.main.async { reply(result, nil) }
            }
        case "back.state":
            guard let state = payload["state"] as? String, let revision = payload["revision"] as? Int else {
                complete(false)
                return
            }
            backState = state
            backRevision = revision
            complete(true)
        case "request.open":
            guard let id, let urlString = payload["url"] as? String,
                  let url = URL(string: urlString), Self.validWebURL(url),
                  let method = payload["method"] as? String, ["GET", "POST"].contains(method),
                  let body = payload["body"] as? String, let accept = payload["accept"] as? String,
                  let apiToken = payload["apiToken"] as? String else {
                reply(nil, "Invalid ReMe request")
                return
            }
            requests.open(id: id, url: url, method: method, body: body, accept: accept,
                          apiToken: apiToken, platformAuthorization: payload["platformAuthorization"] as? String ?? "",
                          ifMatch: payload["ifMatch"] as? String ?? "",
                          followRedirects: payload["followRedirects"] as? Bool ?? false, reply: reply)
        case "request.read":
            guard let id else {
                reply(nil, "Invalid ReMe request")
                return
            }
            requests.read(id: id, reply: reply)
        case "request.cancel":
            if let id { requests.cancel(id: id) }
            reply(true, nil)
        case "openExternal":
            guard let value, let url = URL(string: value), Self.validWebURL(url) else {
                complete(false)
                return
            }
            UIApplication.shared.open(url) { complete($0) }
        case "theme":
            guard let value, value == "dark" || value == "light" else {
                complete(false)
                return
            }
            applyTheme(dark: value == "dark")
            complete(true)
        default:
            complete(false)
        }
    }
}

private final class StudioLocation: NSObject, CLLocationManagerDelegate {
    private let manager = CLLocationManager()
    private var reply: (([String: Any]) -> Void)?
    private var timeout: Timer?
    private var requesting = false

    override init() {
        super.init()
        manager.desiredAccuracy = kCLLocationAccuracyHundredMeters
        manager.delegate = self
    }

    func request(prompt: Bool, reply: @escaping ([String: Any]) -> Void) {
        guard self.reply == nil, UIApplication.shared.applicationState == .active else {
            reply(["success": false])
            return
        }
        self.reply = reply
        if manager.authorizationStatus == .notDetermined && prompt {
            manager.requestWhenInUseAuthorization()
        } else {
            authorized()
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        guard manager.authorizationStatus != .notDetermined else { return }
        authorized()
    }

    private func authorized() {
        guard reply != nil, !requesting else { return }
        switch manager.authorizationStatus {
        case .authorizedAlways, .authorizedWhenInUse:
            requesting = true
            timeout = Timer.scheduledTimer(withTimeInterval: 12, repeats: false) { [weak self] _ in
                self?.cancel()
            }
            manager.requestLocation()
        default:
            finish(["success": false, "denied": true])
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let sample = locations.last, sample.horizontalAccuracy >= 0 else {
            cancel()
            return
        }
        let fix: [String: Any] = [
            "latitude": sample.coordinate.latitude,
            "longitude": sample.coordinate.longitude,
            "accuracy_m": sample.horizontalAccuracy,
            "captured_at": ISO8601DateFormatter().string(from: sample.timestamp),
        ]
        finish(["success": true, "fix": fix])
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        finish(["success": false, "denied": (error as? CLError)?.code == .denied])
    }

    func cancel() {
        finish(["success": false])
    }

    private func finish(_ result: [String: Any]) {
        let callback = reply
        reply = nil
        requesting = false
        timeout?.invalidate()
        timeout = nil
        manager.stopUpdatingLocation()
        callback?(result)
    }
}

private final class StudioBridge: NSObject, WKScriptMessageHandlerWithReply {
    weak var controller: StudioViewController?

    init(controller: StudioViewController) { self.controller = controller }

    func userContentController(
        _ userContentController: WKUserContentController, didReceive message: WKScriptMessage,
        replyHandler: @escaping (Any?, String?) -> Void
    ) {
        guard let controller else {
            replyHandler(nil, "Studio is unavailable")
            return
        }
        controller.handle(message, reply: replyHandler)
    }
}
