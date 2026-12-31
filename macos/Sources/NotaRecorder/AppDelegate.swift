import AppKit
import AVFoundation
import RecorderCore

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private let statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    private var controller: RecorderController!
    private var watch: Timer?
    private var askOnceReady = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        do {
            let client = Settings.serverURL.map { NotaClient(baseURL: $0) } ?? NotaClient()
            let server = ServerLauncher(client: client)
            controller = RecorderController(.init(
                client: client,
                outbox: try Outbox(folder: Settings.recordingsFolder),
                prompts: PromptPanel(),
                makeRecorder: { try ConversationRecorder(url: $0, callProcesses: $1, onStatus: $2) },
                requestMicrophone: { answer in
                    AVCaptureDevice.requestAccess(for: .audio) { granted in DispatchQueue.main.async { answer(granted) } }
                },
                ensureServerRuns: server.ensureRunning,
                detectsCalls: { Settings.detectsCalls },
                recordsAutomatically: Settings.recordsAutomatically,
                open: { NSWorkspace.shared.open($0) }))
        } catch {
            let alert = NSAlert(error: error)
            alert.runModal()
            return NSApp.terminate(nil)
        }
        let menu = NSMenu()
        menu.delegate = self
        statusItem.menu = menu
        controller.onChange = { [weak self] in self?.updateStatusItem() }
        updateStatusItem()
        controller.deliverPending()   // left over from last time
        let timer = Timer(timeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.controller.update(AudioProcess.active(), at: ProcessInfo.processInfo.systemUptime)
            }
        }
        RunLoop.main.add(timer, forMode: .common)   // also while the menu is open
        watch = timer
        if askOnceReady { controller.ask() }
    }

    /// nota-recorder://show, from the button in Nota's Record tab. A link only
    /// ever asks: any web page can open one, so it must not start a recording.
    /// If the link starts the app, it arrives before the app has finished launching.
    func application(_ application: NSApplication, open urls: [URL]) {
        if let controller { controller.ask() } else { askOnceReady = true }
    }

    /// Quitting ends a recording properly; it is transcribed on the next start.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let controller, controller.session != nil else { return .terminateNow }
        controller.stop { NSApp.reply(toApplicationShouldTerminate: true) }
        return .terminateLater
    }

    // MARK: - Status item

    private func updateStatusItem() {
        guard let button = statusItem.button else { return }
        let recording = controller.session != nil
        // Stays visible after the message about it has been closed.
        let problem = controller.session?.status.problem != nil
        let image = NSImage(
            systemSymbolName: problem ? "exclamationmark.triangle.fill" : recording ? "record.circle.fill" : "waveform",
            accessibilityDescription: "Nota Recorder" + (recording ? ", recording" : "") + (problem ? ", with a problem" : ""))
        image?.isTemplate = !recording
        button.image = recording
            ? image?.withSymbolConfiguration(.init(paletteColors: [.systemRed])) : image
        button.imagePosition = .imageLeading
        button.font = .monospacedDigitSystemFont(ofSize: 0, weight: .regular)
        button.title = controller.session.map { " " + Self.clock($0.status.seconds) } ?? ""
    }

    private static func clock(_ seconds: Double) -> String {
        Duration.seconds(seconds).formatted(.time(pattern: seconds < 3600 ? .minuteSecond : .hourMinuteSecond))
    }

    // MARK: - Menu, built anew each time it opens

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        if let session = controller.session {
            label(menu, "Recording · \(session.status.microphoneName) + computer audio")
            if let problem = session.status.problem { label(menu, problem) }
            item(menu, "Stop and Transcribe", #selector(stop))
            item(menu, "Discard Recording…", #selector(discard))
        } else {
            label(menu, controller.isStarting ? "Starting…"
                : !controller.activity.isEmpty ? controller.activity
                : Settings.detectsCalls ? "Waiting for a call" : "Call detection is off")
            if !controller.isStarting { item(menu, "Record Now", #selector(record)) }
        }
        let waiting = controller.undelivered
        if waiting > 0 { item(menu, "Send \(waiting) Waiting Recording\(waiting == 1 ? "" : "s")", #selector(retry)) }
        menu.addItem(.separator())
        item(menu, "Open Nota.ai", #selector(openNota))
        menu.addItem(.separator())
        item(menu, "Offer to Record When a Call Starts", #selector(toggleDetection), on: Settings.detectsCalls)

        let automatic = NSMenu()
        for app in CallApp.known {
            item(automatic, app.name, #selector(toggleAutomatic(_:)), on: Settings.recordsAutomatically(app)).representedObject = app.id
        }
        let parent = NSMenuItem(title: "Record Without Asking", action: nil, keyEquivalent: "")
        parent.submenu = automatic
        parent.isEnabled = Settings.detectsCalls
        menu.addItem(parent)
        item(menu, "Start at Login", #selector(toggleLogin), on: Settings.startsAtLogin)
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit Nota Recorder", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
    }

    private func label(_ menu: NSMenu, _ title: String) {
        menu.addItem(withTitle: title, action: nil, keyEquivalent: "").isEnabled = false
    }

    @discardableResult
    private func item(_ menu: NSMenu, _ title: String, _ action: Selector, on: Bool = false) -> NSMenuItem {
        let item = menu.addItem(withTitle: title, action: action, keyEquivalent: "")
        item.target = self
        item.state = on ? .on : .off
        return item
    }

    @objc private func record() { controller.start() }
    @objc private func stop() { controller.stop() }
    @objc private func retry() { controller.retryDelivery() }
    @objc private func openNota() { controller.openNota() }
    @objc private func toggleDetection() { Settings.detectsCalls.toggle() }

    @objc private func discard() {
        controller.discard {
            let alert = NSAlert()
            alert.messageText = "Discard this recording?"
            alert.informativeText = "It has not been transcribed and cannot be restored."
            alert.addButton(withTitle: "Discard").hasDestructiveAction = true
            alert.addButton(withTitle: "Keep")
            NSApp.activate()
            return alert.runModal() == .alertFirstButtonReturn
        }
    }

    @objc private func toggleAutomatic(_ sender: NSMenuItem) {
        guard let app = CallApp.known.first(where: { $0.id == sender.representedObject as? String }) else { return }
        Settings.setRecordsAutomatically(sender.state == .off, app)
    }

    @objc private func toggleLogin() {
        do { try Settings.setStartsAtLogin(!Settings.startsAtLogin) } catch { NSAlert(error: error).runModal() }
    }
}
