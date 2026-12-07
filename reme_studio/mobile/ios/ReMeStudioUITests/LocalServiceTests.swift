import XCTest

final class LocalServiceTests: XCTestCase {
    func testEdgeBackCancelsThenReturnsThroughSettingsToChat() {
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launch()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        let web = openConnection(app, endpoint: endpoint)
        let edge = app.coordinate(withNormalizedOffset: CGVector(dx: 0.005, dy: 0.52))
        let short = app.coordinate(withNormalizedOffset: CGVector(dx: 0.09, dy: 0.52))
        let full = app.coordinate(withNormalizedOffset: CGVector(dx: 0.82, dy: 0.52))
        edge.press(forDuration: 0.15, thenDragTo: short, withVelocity: .slow, thenHoldForDuration: 0.25)
        XCTAssertTrue(labeled(web.buttons, "添加连接", "Add connection").isHittable)
        edge.press(forDuration: 0.15, thenDragTo: full)
        XCTAssertTrue(labeled(web.buttons, "高级", "Advanced").waitForExistence(timeout: 5))
        edge.press(forDuration: 0.15, thenDragTo: full)
        let menu = labeled(web.descendants(matching: .any), "展开侧栏", "Show sidebar")
        XCTAssertTrue(menu.waitForExistence(timeout: 5), web.debugDescription)
        edge.press(forDuration: 0.15, thenDragTo: full)
        XCTAssertTrue(menu.isHittable)
    }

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

    func testSendButtonKeepsEditingReadyForAnotherMessage() throws {
        guard let endpoint = ProcessInfo.processInfo.environment["REME_TEST_SEND_ENDPOINT"] else {
            throw XCTSkip("Set REME_TEST_SEND_ENDPOINT to a test service that accepts chat messages.")
        }
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let web = openConnection(app, endpoint: endpoint)
        goHome(web)
        let input = web.textViews.firstMatch
        input.tap()
        input.typeText("First mobile message")
        labeled(web.buttons, "发送消息", "Send message").tap()
        XCTAssertTrue(web.staticTexts["First mobile message"].waitForExistence(timeout: 10), web.debugDescription)
        app.typeText("Next draft")
        XCTAssertEqual(input.value as? String, "Next draft")
    }

    func testFailedConnectionKeepsTheCurrentService() {
        let app = XCUIApplication()
        continueAfterFailure = false
        app.launch()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        let web = openConnection(app, endpoint: endpoint)
        labeled(web.buttons, "添加连接", "Add connection").tap()
        connect(web, endpoint: "http://127.0.0.1:23339")
        let cancel = labeled(web.buttons, "取消", "Cancel")
        let finished = XCTNSPredicateExpectation(predicate: NSPredicate { _, _ in cancel.isEnabled }, object: nil)
        XCTAssertEqual(XCTWaiter.wait(for: [finished], timeout: 40), .completed)
        XCTAssertTrue(connectionField(web).isHittable, web.debugDescription)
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

    func testResetDeviceSettingsRequiresConfirmationAndPersistsAcrossRestart() {
        let app = XCUIApplication()
        let endpoint = ProcessInfo.processInfo.environment["REME_TEST_ENDPOINT"] ?? "http://127.0.0.1:2333"
        continueAfterFailure = false
        app.launch()
        let web = openConnection(app, endpoint: endpoint)
        let reset = labeled(web.buttons, "重置本机设置", "Reset device settings")
        XCTAssertFalse(reset.exists)
        let back = labeled(web.buttons, "后退", "Back")
        let advanced = labeled(web.buttons, "高级", "Advanced")
        back.tap()
        advanced.tap()
        reset.tap()
        labeled(web.buttons, "取消", "Cancel").tap()

        back.tap()
        labeled(web.buttons, "连接", "Connection").tap()
        assertConnected(web, endpoint: endpoint)
        back.tap()
        advanced.tap()
        reset.tap()
        reset.tap()
        let setup = labeled(web.buttons, "保存并连接", "Save and connect")
        XCTAssertTrue(setup.waitForExistence(timeout: 15), web.debugDescription)
        app.terminate()
        app.launch()
        let restarted = app.webViews.firstMatch
        XCTAssertTrue(labeled(restarted.buttons, "保存并连接", "Save and connect").waitForExistence(timeout: 60),
                      restarted.debugDescription)
        XCTAssertFalse(restarted.staticTexts[endpoint].exists)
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
        let overview = labeled(web.buttons, "总览", "Overview")
        XCTAssertTrue(overview.waitForExistence(timeout: 10))
        capture(app, "proactive-directory")
        let addFromDirectory = labeled(web.buttons, "添加来源", "Add source")
        XCTAssertTrue(addFromDirectory.isHittable)
        addFromDirectory.tap()
        XCTAssertTrue(labeled(web.staticTexts, "添加来源", "Add source").waitForExistence(timeout: 10))
        labeled(web.buttons, "后退", "Back").tap()
        XCTAssertTrue(overview.waitForExistence(timeout: 10))
        overview.tap()
        let titles = [("数据源", "Sources"), ("Proactive Runtime", "Proactive Runtime"),
                      ("收件箱与提醒", "Inbox & reminders")]
        let stages = titles.map { labeled(web.staticTexts, $0.0, $0.1) }
        for stage in stages {
            XCTAssertTrue(stage.waitForExistence(timeout: 20), web.debugDescription)
            XCTAssertGreaterThanOrEqual(stage.frame.minX, web.frame.minX)
            XCTAssertLessThanOrEqual(stage.frame.maxX, web.frame.maxX)
        }
        let positions = stages.map { $0.frame.midY }
        XCTAssertEqual(positions, positions.sorted())
        capture(app, "proactive-vertical-stages")

        let forward = labeled(web.buttons, "向右滚动数据源", "Scroll Sources right")
        if forward.exists {
            XCTAssertGreaterThanOrEqual(forward.frame.height, 44)
            XCTAssertGreaterThanOrEqual(forward.frame.width, 44)
            forward.tap()
            let previous = labeled(web.buttons, "向左滚动数据源", "Scroll Sources left")
            let scrolled = XCTNSPredicateExpectation(predicate: NSPredicate(format: "enabled == true"), object: previous)
            XCTAssertEqual(XCTWaiter.wait(for: [scrolled], timeout: 5), .completed)
            previous.tap()
        }

        let add = labeled(web.buttons, "添加来源", "Add source")
        let deadline = Date().addingTimeInterval(25)
        while !add.isHittable && forward.exists && forward.isEnabled && Date() < deadline {
            forward.tap()
        }
        XCTAssertTrue(add.isHittable, web.debugDescription)
        add.tap()
        XCTAssertTrue(labeled(web.staticTexts, "添加来源", "Add source").waitForExistence(timeout: 10))
        capture(app, "proactive-source-details")
        labeled(web.buttons, "后退", "Back").tap()
        let newTask = labeled(web.buttons, "新建任务", "New task")
        XCTAssertTrue(newTask.waitForExistence(timeout: 10))
        newTask.tap()
        XCTAssertTrue(labeled(web.staticTexts, "新建任务", "New task").waitForExistence(timeout: 10))
        XCTAssertTrue(labeled(web.textFields, "任务名称", "Task name").isHittable, web.debugDescription)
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
        let connectButton = labeled(web.buttons, "保存并连接", "Save and connect")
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
        let edit = labeled(web.buttons, "添加连接", "Add connection")
        XCTAssertTrue(edit.waitForExistence(timeout: 10), web.debugDescription)
        guard let endpoint else { return web }
        if !web.staticTexts[endpoint].exists {
            edit.tap()
            connect(web, endpoint: endpoint)
            XCTAssertTrue(web.staticTexts[endpoint].waitForExistence(timeout: 15), web.debugDescription)
        }
        let activate = labeled(web.buttons, "连接到 \(endpoint)", "Connect to \(endpoint)")
        if activate.exists {
            activate.tap()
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
            labeled(XCUIApplication().descendants(matching: .any), names.0, names.1).tap()
        }
        XCTAssertTrue(field.waitForExistence(timeout: 5), web.debugDescription)
        fillAndConnect(web, field: field, value: local ? String(url.port ?? 80) : endpoint)
    }

    private func fillAndConnect(_ web: XCUIElement, field: XCUIElement, value: String) {
        let current = field.value as? String ?? ""
        if current != value {
            field.coordinate(withNormalizedOffset: CGVector(dx: 0.95, dy: 0.5)).tap()
            if !current.isEmpty {
                field.typeKey(.rightArrow, modifierFlags: .command)
                field.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: current.count))
            }
            field.typeText(value)
            let updated = XCTNSPredicateExpectation(predicate: NSPredicate(format: "value == %@", value), object: field)
            XCTAssertEqual(XCTWaiter.wait(for: [updated], timeout: 10), .completed)
        }
        let save = labeled(web.buttons, "保存", "Save")
        (save.exists ? save : labeled(web.buttons, "保存并连接", "Save and connect")).tap()
    }

    private func assertConnected(_ web: XCUIElement, endpoint: String) {
        XCTAssertTrue(labeled(web.staticTexts, "已连接", "Connected").waitForExistence(timeout: 20), web.debugDescription)
        XCTAssertTrue(web.staticTexts[endpoint].exists, web.debugDescription)
        XCTAssertFalse(labeled(web.buttons, "连接到 \(endpoint)", "Connect to \(endpoint)").exists)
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
