import XCTest

final class LocalServiceTests: XCTestCase {
    func testEmptyHomeAcceptsAMessageDraft() throws {
        guard let endpoint = ProcessInfo.processInfo.environment["REME_TEST_EMPTY_CHAT_ENDPOINT"] else {
            throw XCTSkip("Set REME_TEST_EMPTY_CHAT_ENDPOINT to a service with an empty Remy conversation.")
        }
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let web = openConnection(app, endpoint: endpoint)
        assertConnected(web, endpoint: endpoint)
        goHome(web)

        let greeting = labeled(web.descendants(matching: .any), "今天想做点什么？", "What would you like to do today?")
        XCTAssertTrue(greeting.waitForExistence(timeout: 10), web.debugDescription)
        let input = web.textViews.firstMatch
        XCTAssertTrue(input.isHittable, web.debugDescription)
        let send = labeled(web.buttons, "发送消息", "Send message")
        XCTAssertFalse(send.exists)
        capture(app, "mobile-chat-home")
        input.tap()
        let text = "Hello Remy"
        input.typeText(text)
        let draft = XCTNSPredicateExpectation(predicate: NSPredicate(format: "value == %@", text), object: input)
        XCTAssertEqual(XCTWaiter.wait(for: [draft], timeout: 10), .completed)
        XCTAssertTrue(send.isHittable && send.isEnabled, web.debugDescription)
    }

    func testFailedConnectionKeepsTheCurrentService() {
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        let web = openConnection(app, endpoint: endpoint)
        labeled(web.buttons, "更改连接", "Change connection").tap()
        let address = connectionField(web)
        let badValue = address.label == "端口" || address.label == "Port" ? "23339" : "http://127.0.0.1:23339"
        fillAndConnect(web, field: address, value: badValue)
        let cancel = labeled(web.buttons, "取消", "Cancel")
        let finished = XCTNSPredicateExpectation(predicate: NSPredicate { _, _ in cancel.isEnabled }, object: nil)
        XCTAssertEqual(XCTWaiter.wait(for: [finished], timeout: 40), .completed)
        XCTAssertTrue(address.isHittable, web.debugDescription)
        XCTAssertTrue(web.staticTexts[endpoint].exists)
        capture(app, "connection-failed-with-current-service")
        cancel.tap()
        assertConnected(web, endpoint: endpoint)
    }

    func testConnectsOnLaunchAndAfterRestart() {
        let app = XCUIApplication()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        continueAfterFailure = false
        app.launch()
        assertConnected(openConnection(app, endpoint: endpoint), endpoint: endpoint)
        app.terminate()
        app.launch()
        assertConnected(openConnection(app), endpoint: endpoint)
    }

    func testFloatingMenusAndConfirmationsStayAccessible() {
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        let web = openConnection(app, endpoint: endpoint)
        openNavigation(web)
        let clear = labeled(web.descendants(matching: .any), "清空上下文", "Clear context")
        XCTAssertTrue(clear.waitForExistence(timeout: 10), web.debugDescription)
        XCTAssertGreaterThanOrEqual(clear.frame.height, 44)
        XCTAssertGreaterThanOrEqual(clear.frame.minY, web.frame.minY + 8)
        XCTAssertLessThanOrEqual(clear.frame.maxY, web.frame.maxY - 8)
        clear.tap()
        let cancel = labeled(web.buttons, "取消", "Cancel")
        XCTAssertTrue(cancel.waitForExistence(timeout: 10), web.debugDescription)
        XCTAssertTrue(cancel.isHittable)
        XCTAssertLessThanOrEqual(cancel.frame.maxY, web.frame.maxY)
        capture(app, "safe-confirmation-dialog")
        cancel.tap()
    }

    func testGlobalNavigationPreservesDraftsAndOpensIndependentPages() {
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        let web = openConnection(app, endpoint: endpoint)
        openNavigation(web)
        let names = [("主动智能", "Proactive Intelligence"), ("随记", "Notebook"), ("记忆", "Memory")]
        let entries = names.map { labeled(web.buttons, $0.0, $0.1) }
        for entry in entries { XCTAssertTrue(entry.isHittable, web.debugDescription) }
        XCTAssertEqual(entries.map { $0.frame.midX }, entries.map { $0.frame.midX }.sorted())
        capture(app, "global-navigation")
        entries[0].tap()
        XCTAssertTrue(labeled(web.buttons, "新建任务", "New task").waitForExistence(timeout: 10))
        openDestination(web, "随记", "Notebook")
        labeled(web.buttons, "想法", "Ideas").tap()
        capture(app, "notebook-ideas")
        openDestination(web, "记忆", "Memory")
        labeled(web.buttons, "每日记忆", "Daily").tap()
        capture(app, "memory-daily")
        openDestination(web, "设置", "Settings")
        labeled(web.buttons, "版本与更新", "Version & updates").tap()
        XCTAssertTrue(labeled(web.buttons, "查看发行版本", "View releases").waitForExistence(timeout: 10))
        capture(app, "settings-about")
        goHome(web)
        let input = web.textViews.firstMatch
        XCTAssertTrue(input.waitForExistence(timeout: 10), web.debugDescription)
        input.tap()
        input.typeText("navigation draft")
        openDestination(web, "随记", "Notebook")
        goHome(web)
        XCTAssertEqual(input.value as? String, "navigation draft")
        capture(app, "remy-preserved-draft")
    }

    func testKeyboardKeepsTheComposerAboveIt() throws {
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        let web = openConnection(app, endpoint: endpoint)
        goHome(web)
        let input = web.textViews.firstMatch
        XCTAssertTrue(input.waitForExistence(timeout: 10), web.debugDescription)
        input.tap()
        guard app.keyboards.firstMatch.waitForExistence(timeout: 5) else {
            throw XCTSkip("The simulator has no onscreen keyboard")
        }
        XCTAssertFalse(labeled(web.buttons, "设置", "Settings").exists)
        XCTAssertLessThanOrEqual(input.frame.maxY, app.keyboards.firstMatch.frame.minY)
        capture(app, "remy-keyboard")
    }

    func testMicrophoneCanBeCanceledAndRestarted() {
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        let web = openConnection(app, endpoint: endpoint)
        goHome(web)
        for attempt in 1...2 {
            let start = labeled(web.switches, "开始录音", "Start recording")
            XCTAssertTrue(start.waitForExistence(timeout: 10), web.debugDescription)
            XCTAssertTrue(start.isEnabled, web.debugDescription)
            start.tap()
            awaitRecording(app, web: web)
            capture(app, "microphone-attempt-\(attempt)")
            let cancel = labeled(web.buttons, "取消录音", "Cancel recording")
            XCTAssertTrue(cancel.exists, web.debugDescription)
            cancel.tap()
            XCTAssertTrue(start.waitForExistence(timeout: 10), web.debugDescription)
            XCTAssertFalse(cancel.exists, web.debugDescription)
        }
    }

    func testSlidingUpFromTheFieldOrMicrophoneDiscardsTheRecording() throws {
        guard let endpoint = ProcessInfo.processInfo.environment["REME_TEST_EMPTY_CHAT_ENDPOINT"] else {
            throw XCTSkip("Set REME_TEST_EMPTY_CHAT_ENDPOINT to a test service with voice input enabled.")
        }
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let web = openConnection(app, endpoint: endpoint)
        goHome(web)
        let input = web.textViews.firstMatch
        let mic = labeled(web.switches, "开始录音", "Start recording")
        XCTAssertTrue(mic.waitForExistence(timeout: 10), web.debugDescription)
        // Grant WebKit's microphone prompt before a drag so it cannot consume pointer-up.
        mic.tap()
        awaitRecording(app, web: web)
        labeled(web.buttons, "取消录音", "Cancel recording").tap()
        let origin = CGVector(dx: 0.5, dy: 0.5)
        for control in [input, mic] {
            let start = control.coordinate(withNormalizedOffset: origin)
            let above = start.withOffset(CGVector(dx: 0, dy: -105))
            start.press(forDuration: 1.0, thenDragTo: above, withVelocity: .slow, thenHoldForDuration: 0.3)
            XCTAssertTrue(mic.isHittable && mic.isEnabled, web.debugDescription)
            XCTAssertFalse(labeled(web.buttons, "发送消息", "Send message").exists)
            XCTAssertFalse(labeled(web.buttons, "取消录音", "Cancel recording").exists)
            XCTAssertFalse(app.keyboards.firstMatch.exists)
        }
        input.tap()
        input.typeText("R")
        XCTAssertTrue(labeled(web.buttons, "发送消息", "Send message").waitForExistence(timeout: 10))
    }

    func testProactiveOverviewUsesVerticalStagesAndSharedDetails() {
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        let web = openConnection(app, endpoint: endpoint)
        openDestination(web, "主动智能", "Proactive Intelligence")
        let names = [("数据源", "Sources"), ("事件收件箱", "Event inbox"), ("任务", "Tasks"),
                     ("Remy 收件箱", "Remy inbox"), ("提醒", "Reminders")]
        let stages = names.map { labeled(web.staticTexts, $0.0, $0.1) }
        for stage in stages {
            XCTAssertTrue(stage.waitForExistence(timeout: 20), web.debugDescription)
            XCTAssertGreaterThanOrEqual(stage.frame.minX, web.frame.minX)
            XCTAssertLessThanOrEqual(stage.frame.maxX, web.frame.maxX)
        }
        let positions = stages.map { $0.frame.midY }
        XCTAssertEqual(positions, positions.sorted())
        capture(app, "proactive-vertical-stages")

        let expandSources = labeled(web.buttons, "展开数据源", "Expand Sources")
        let expandInbox = labeled(web.buttons, "展开事件收件箱", "Expand Event inbox")
        XCTAssertGreaterThanOrEqual(expandSources.frame.height, 44)
        expandSources.tap()
        let collapseSources = labeled(web.buttons, "收起数据源", "Collapse Sources")
        XCTAssertTrue(collapseSources.waitForExistence(timeout: 10), web.debugDescription)
        XCTAssertTrue(expandInbox.exists, "Opening sources must leave the inbox collapsed")
        XCTAssertGreaterThan(stages[1].frame.midY, positions[1] + 40)
        capture(app, "proactive-expanded-stages")
        expandInbox.tap()
        let collapseInbox = labeled(web.buttons, "收起事件收件箱", "Collapse Event inbox")
        XCTAssertTrue(collapseInbox.waitForExistence(timeout: 10), web.debugDescription)
        XCTAssertTrue(collapseSources.exists, "Opening the inbox must preserve source expansion")
        collapseSources.tap()
        XCTAssertTrue(collapseInbox.exists, "Closing sources must leave the inbox expanded")
        XCTAssertTrue(expandSources.exists)
        collapseInbox.tap()

        labeled(web.buttons, "添加来源", "Add source").tap()
        let close = labeled(web.buttons, "关闭详情", "Close details")
        XCTAssertTrue(close.waitForExistence(timeout: 10), web.debugDescription)
        XCTAssertGreaterThanOrEqual(close.frame.height, 44)
        capture(app, "proactive-source-details")
        close.tap()
        XCTAssertTrue(labeled(web.staticTexts, "数据源", "Sources").waitForExistence(timeout: 10))
    }

    func testMemoryCategoriesStayInsideThePage() {
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        let web = openConnection(app, endpoint: endpoint)
        openDestination(web, "记忆", "Memory")
        let names = [("工作区", "Workspace"), ("每日记忆", "Daily"), ("知识库", "Knowledge"), ("记忆标签", "Tags")]
        let controls = names.map { labeled(web.buttons, $0.0, $0.1) }
        for control in controls {
            XCTAssertTrue(control.waitForExistence(timeout: 10), web.debugDescription)
            XCTAssertGreaterThanOrEqual(control.frame.height, 44)
            XCTAssertLessThanOrEqual(control.frame.maxX, web.frame.maxX)
        }
        XCTAssertEqual(controls.map { $0.frame.midX }, controls.map { $0.frame.midX }.sorted())
        for index in [1, 2, 3, 0] {
            controls[index].tap()
            XCTAssertFalse(labeled(web.buttons, "收起侧栏", "Hide sidebar").exists)
            capture(app, "memory-category-\(index)")
        }
    }

    func testMobileMenusRemainDismissibleDuringTransitions() {
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        let web = openConnection(app, endpoint: endpoint)
        openNavigation(web)
        let clear = labeled(web.descendants(matching: .any), "清空上下文", "Clear context")
        XCTAssertTrue(clear.waitForExistence(timeout: 10), web.debugDescription)
        clear.tap()
        let cancel = labeled(web.buttons, "取消", "Cancel")
        XCTAssertTrue(cancel.waitForExistence(timeout: 10), web.debugDescription)
        cancel.tap()

        openNavigation(web)
        XCTAssertTrue(clear.waitForExistence(timeout: 10), web.debugDescription)
        web.coordinate(withNormalizedOffset: CGVector(dx: 0.96, dy: 0.5)).tap()
        let dismissed = XCTNSPredicateExpectation(
            predicate: NSPredicate { _, _ in !clear.exists }, object: nil
        )
        XCTAssertEqual(XCTWaiter.wait(for: [dismissed], timeout: 5), .completed, web.debugDescription)
        capture(app, "mobile-menu-dismissed")
    }

    // Opt in only with a dedicated backend: this test intentionally restarts it.
    func testManagesBackendThroughNativeRequests() throws {
        guard let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] else {
            throw XCTSkip("Set REME_TEST_ENDPOINT to a configured ReMe test instance")
        }
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let web = openConnection(app, endpoint: endpoint)
        goHome(web)
        openDestination(web, "设置", "Settings")
        labeled(web.buttons, "工作区", "Workspace").tap()
        let workspace = labeled(web.textFields, "工作区路径", "Workspace path")
        XCTAssertTrue(workspace.waitForExistence(timeout: 15), web.debugDescription)
        let restart = labeled(web.buttons, "重启后端", "Restart backend")
        restart.tap()
        let restarting = labeled(web.staticTexts, "正在重启后端…", "Restarting backend…")
        XCTAssertTrue(restarting.waitForExistence(timeout: 10))
        let completed = XCTNSPredicateExpectation(
            predicate: NSPredicate { _, _ in !restarting.exists && restart.isEnabled }, object: nil
        )
        XCTAssertEqual(XCTWaiter.wait(for: [completed], timeout: 45), .completed, web.debugDescription)
    }

    private func awaitRecording(_ app: XCUIApplication, web: XCUIElement) {
        let finish = labeled(web.switches, "结束录音", "Finish recording")
        let owners = [app, XCUIApplication(bundleIdentifier: "com.apple.springboard")]
        let ready = XCTNSPredicateExpectation(predicate: NSPredicate { _, _ in
            for owner in owners {
                let allow = self.labeled(owner.alerts.buttons, "允许", "Allow")
                if allow.exists { allow.tap() }
            }
            return finish.exists
        }, object: web)
        XCTAssertEqual(XCTWaiter.wait(for: [ready], timeout: 35), .completed, web.debugDescription)
    }

    private func openConnection(_ app: XCUIApplication, endpoint: String? = nil) -> XCUIElement {
        let web = app.webViews.firstMatch
        let menu = labeled(web.descendants(matching: .any), "展开侧栏", "Show sidebar")
        XCTAssertTrue(web.waitForExistence(timeout: 30), app.debugDescription)
        let connectButton = labeled(web.buttons, "连接 ReMe 服务", "Connect to ReMe service")
        if let endpoint {
            let ready = XCTNSPredicateExpectation(predicate: NSPredicate { _, _ in
                menu.exists || connectButton.exists
            }, object: web)
            XCTAssertEqual(XCTWaiter.wait(for: [ready], timeout: 60), .completed, web.debugDescription)
            if !menu.exists && connectButton.exists { connect(web, endpoint: endpoint) }
        }
        XCTAssertTrue(menu.waitForExistence(timeout: 60), web.debugDescription)
        openDestination(web, "设置", "Settings")
        let connection = labeled(web.buttons, "连接", "Connection")
        connection.tap()
        let edit = labeled(web.buttons, "更改连接", "Change connection")
        XCTAssertTrue(edit.waitForExistence(timeout: 10), web.debugDescription)
        if let endpoint, !web.staticTexts[endpoint].exists {
            edit.tap()
            connect(web, endpoint: endpoint)
            // Switching workspaces resets navigation to the settings root.
            XCTAssertTrue(connection.waitForExistence(timeout: 20), web.debugDescription)
            connection.tap()
            XCTAssertTrue(edit.waitForExistence(timeout: 10), web.debugDescription)
        }
        return web
    }

    private func goHome(_ web: XCUIElement) {
        let menu = labeled(web.descendants(matching: .any), "展开侧栏", "Show sidebar")
        for _ in 0..<12 {
            if menu.waitForExistence(timeout: 2) && menu.isHittable { return }
            let back = labeled(web.buttons, "后退", "Back")
            XCTAssertTrue(back.waitForExistence(timeout: 5), web.debugDescription)
            back.tap()
        }
        XCTAssertTrue(menu.waitForExistence(timeout: 5), web.debugDescription)
    }

    private func openNavigation(_ web: XCUIElement) {
        goHome(web)
        let menu = labeled(web.descendants(matching: .any), "展开侧栏", "Show sidebar")
        menu.tap()
        let close = labeled(web.buttons, "收起侧栏", "Hide sidebar")
        XCTAssertTrue(close.waitForExistence(timeout: 10), web.debugDescription)
        XCTAssertGreaterThanOrEqual(close.frame.height, 44)
    }

    private func openDestination(_ web: XCUIElement, _ chinese: String, _ english: String) {
        openNavigation(web)
        let entry = labeled(web.buttons, chinese, english)
        XCTAssertTrue(entry.waitForExistence(timeout: 10), web.debugDescription)
        entry.tap()
        XCTAssertTrue(labeled(web.buttons, "后退", "Back").waitForExistence(timeout: 10), web.debugDescription)
    }

    private func connectionField(_ web: XCUIElement) -> XCUIElement {
        let port = labeled(web.textFields, "端口", "Port")
        return port.exists ? port : labeled(web.textFields, "ReMe 服务地址", "ReMe service URL")
    }

    private func connect(_ web: XCUIElement, endpoint: String) {
        let url = URL(string: endpoint)!
        let local = url.scheme == "http" && url.host == "127.0.0.1" && url.path.isEmpty
        let names = local ? ("本机服务", "Local service") : ("自建服务", "Self-hosted service")
        let field = labeled(web.textFields, local ? "端口" : "ReMe 服务地址", local ? "Port" : "ReMe service URL")
        if !field.exists {
            labeled(web.descendants(matching: .any), "连接方式", "Connection method").tap()
            labeled(XCUIApplication().descendants(matching: .any), names.0, names.1).tap()
        }
        XCTAssertTrue(field.waitForExistence(timeout: 5), web.debugDescription)
        fillAndConnect(web, field: field, value: local ? String(url.port ?? 80) : endpoint)
    }

    private func fillAndConnect(_ web: XCUIElement, field: XCUIElement, value: String) {
        let current = field.value as? String ?? ""
        if current != value {
            field.tap()
            field.typeKey("a", modifierFlags: .command)
            field.typeText(value)
            let updated = XCTNSPredicateExpectation(predicate: NSPredicate(format: "value == %@", value), object: field)
            XCTAssertEqual(XCTWaiter.wait(for: [updated], timeout: 10), .completed)
        }
        labeled(web.buttons, "连接 ReMe 服务", "Connect to ReMe service").tap()
    }

    private func assertConnected(_ web: XCUIElement, endpoint: String) {
        XCTAssertTrue(labeled(web.staticTexts, "已连接", "Connected").waitForExistence(timeout: 20), web.debugDescription)
        XCTAssertTrue(web.staticTexts[endpoint].exists, web.debugDescription)
    }

    private func capture(_ app: XCUIApplication, _ name: String) {
        let attachment = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    private func labeled(_ query: XCUIElementQuery, _ chinese: String, _ english: String) -> XCUIElement {
        query.matching(NSPredicate(format: "label IN %@", [chinese, english])).firstMatch
    }
}
