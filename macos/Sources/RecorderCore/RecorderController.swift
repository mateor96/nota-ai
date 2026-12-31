import CoreAudio
import Foundation

/// What RecorderController needs from a recorder; ConversationRecorder in the app.
public protocol Recorder: AnyObject {
    func start(completion: @escaping (Error?) -> Void)
    func stop(completion: @escaping (Result<Double, Error>) -> Void)
}
extension ConversationRecorder: Recorder {}

/// Ties it together: notices calls, records them, and sees each recording
/// through to a transcript.
@MainActor
public final class RecorderController {
    /// Everything outside this class, so that tests need no microphone,
    /// windows, server or waiting. Completions arrive on the main queue.
    public struct Environment {
        public typealias RecorderFactory = (
            _ file: URL, _ callProcesses: @escaping () -> [AudioObjectID],
            _ onStatus: @escaping (ConversationRecorder.Status) -> Void) throws -> Recorder

        public var client: NotaClient
        public var outbox: Outbox
        public var prompts: PromptPresenter
        public var makeRecorder: RecorderFactory
        public var requestMicrophone: (@escaping (Bool) -> Void) -> Void
        public var ensureServerRuns: @MainActor () async -> Bool
        public var detectsCalls: () -> Bool
        public var recordsAutomatically: (CallApp) -> Bool
        public var open: (URL) -> Void
        public var sleep: (Double) async -> Void

        public init(
            client: NotaClient, outbox: Outbox, prompts: PromptPresenter,
            makeRecorder: @escaping RecorderFactory,
            requestMicrophone: @escaping (@escaping (Bool) -> Void) -> Void,
            ensureServerRuns: @escaping @MainActor () async -> Bool,
            detectsCalls: @escaping () -> Bool, recordsAutomatically: @escaping (CallApp) -> Bool,
            open: @escaping (URL) -> Void,
            sleep: @escaping (Double) async -> Void = { try? await Task.sleep(for: .seconds($0)) }
        ) {
            self.client = client
            self.outbox = outbox
            self.prompts = prompts
            self.makeRecorder = makeRecorder
            self.requestMicrophone = requestMicrophone
            self.ensureServerRuns = ensureServerRuns
            self.detectsCalls = detectsCalls
            self.recordsAutomatically = recordsAutomatically
            self.open = open
            self.sleep = sleep
        }
    }

    public struct Session {
        public let item: Outbox.Item
        /// The call being recorded; the recording ends with it. Nil when the
        /// user started one by hand.
        public internal(set) var app: CallApp?
        public internal(set) var status = ConversationRecorder.Status()
        let recorder: Recorder
        var isStopping = false
        var warnings: Set<Warning> = []
    }
    enum Warning { case silentMicrophone, silentComputer, device }

    public private(set) var session: Session? { didSet { onChange() } }
    public private(set) var isStarting = false { didSet { onChange() } }
    /// What is going on besides recording, for the menu.
    public private(set) var activity = "" { didSet { if activity != oldValue { onChange() } } }
    public var onChange: () -> Void = {}

    private let environment: Environment
    private var outbox: Outbox { environment.outbox }
    private var detector = CallDetector()

    private var showing: Prompt.Kind?
    private var heldBack: Prompt?
    private var countdown: Task<Void, Never>?

    /// The recording being made, from before its first sample until it is complete.
    private var unfinished: Outbox.Item?
    /// The user is being asked whether to throw this one away.
    private var inQuestion: Outbox.Item?
    /// Turned down by the server; not sent again until asked to.
    private var refused: Set<String> = []
    private var stopHandlers: [() -> Void] = []
    private var delivery: Task<Void, Never>?

    public init(_ environment: Environment) { self.environment = environment }

    // MARK: - Calls

    /// Call once a second with what the processes on this Mac are doing.
    public func update(_ processes: [AudioProcess], at now: Double) {
        switch detector.update(processes, at: now) {
        case .started(let app):
            if let session {
                // Started by hand a moment ago, for this very call: end with it.
                // Later on, a call may be a side matter in a recorded meeting.
                if session.app == nil, session.status.seconds < 15 { self.session?.app = app }
            } else if !isStarting, environment.detectsCalls() {
                if environment.recordsAutomatically(app) { startCountdown(app) } else { ask(app) }
            }
        case .perhapsEnded(let app):
            if session?.app == app { askWhetherOver(app) }
        case .resumed(let app):
            // While recording, "Is the call over?" is the only question there is.
            if session?.app == app, showing == .question { closePrompt() }
        case .ended(let app):
            cancelCountdown()
            if session?.app == app { stop() }
            else if session == nil, showing == .question { closePrompt() }
        case nil:
            break
        }
    }

    /// Bring up the question by hand, e.g. from Nota's Record tab.
    public func ask() {
        guard session == nil, !isStarting else { return }
        ask(detector.current)
    }

    private func ask(_ app: CallApp?) {
        cancelCountdown()
        present(Prompt(
            kind: .question, symbol: "waveform",
            title: app.map { "\($0.name) call" } ?? "Record a call",
            text: "Record your microphone and the computer's audio?",
            primary: .init(title: "Record") { [weak self] in self?.start(app) },
            secondary: .init(title: "Not now") {},
            offersConsentNotice: true))
    }

    private func startCountdown(_ app: CallApp) {
        cancelCountdown()
        func title(_ seconds: Int) -> String { "Recording this \(app.name) call in \(seconds) s" }
        let cancel: @MainActor () -> Void = { [weak self] in self?.cancelCountdown() }
        present(Prompt(
            kind: .question, symbol: "record.circle", title: title(5),
            text: "You chose to record \(app.name) calls automatically.",
            primary: .init(title: "Record now") { [weak self] in self?.start(app) },
            secondary: .init(title: "Don't record", run: cancel), dismissed: cancel))
        countdown = Task { [weak self, environment] in
            for left in stride(from: 5, to: 0, by: -1) {
                environment.prompts.update(title: title(left))
                await environment.sleep(1)
                if Task.isCancelled { return }
            }
            self?.start(app)
        }
    }

    private func cancelCountdown() {
        countdown?.cancel()
        countdown = nil
    }

    private func askWhetherOver(_ app: CallApp) {
        present(Prompt(
            kind: .question, symbol: "questionmark.circle", title: "Is the call over?",
            text: "The microphone is no longer in use, but the browser still plays audio. Without an answer the recording ends in a few minutes.",
            primary: .init(title: "Stop and Transcribe") { [weak self] in self?.stop() },
            secondary: .init(title: "Keep Recording") { [weak self] in self?.detector.keepCurrent() }))
    }

    // MARK: - Recording

    public func start() { start(detector.current) }

    private func start(_ app: CallApp?) {
        guard session == nil, !isStarting else { return }
        cancelCountdown()
        closePrompt()
        isStarting = true
        environment.requestMicrophone { [weak self] granted in
            MainActor.assumeIsolated { self?.start(app, microphoneGranted: granted) }
        }
    }

    private func start(_ app: CallApp?, microphoneGranted: Bool) {
        guard microphoneGranted else {
            isStarting = false
            return warnAboutPermission("Nota Recorder may not use the microphone",
                                       "Allow it in System Settings, then start the recording again.", pane: "Privacy_Microphone")
        }
        do {
            let (item, wav) = try outbox.begin(title: app.map { "\($0.name) call" } ?? "Call")
            unfinished = item
            let apps = app.map { [$0] } ?? CallApp.known
            let recorder = try environment.makeRecorder(wav) {
                AudioProcess.active().filter { process in apps.contains { $0.owns(process) } }.map(\.object)
            } _: { [weak self] status in
                MainActor.assumeIsolated { self?.update(status) }
            }
            recorder.start { [weak self] error in
                MainActor.assumeIsolated { self?.didStart(recorder, item, app, error) }
            }
        } catch {
            isStarting = false
            unfinished = nil   // what there is of it is cleared away as empty
            tell("The recording could not start", error.localizedDescription)
        }
    }

    private func didStart(_ recorder: Recorder, _ item: Outbox.Item, _ app: CallApp?, _ error: Error?) {
        isStarting = false
        if let error {
            unfinished = nil
            outbox.discard(item)
            return tell("The recording could not start", error.localizedDescription)
        }
        // The call may have begun or ended in the meantime: the first start
        // waits for macOS' permission dialogs.
        session = Session(item: item, app: app ?? detector.current, recorder: recorder)
        if let app, detector.current != app { stop() }
    }

    private func update(_ status: ConversationRecorder.Status) {
        guard let session, !session.isStopping else { return }
        self.session?.status = status
        func warnOnce(_ warning: Warning) -> Bool { self.session?.warnings.insert(warning).inserted == true }

        // A missing permission shows as silence, not as an error. A real
        // microphone is never digitally silent; a call may be, for a while.
        if status.cannotSave {
            stop()   // says why; what was saved up to here is transcribed
        } else if status.problem != nil, status.seconds > 5 {
            if warnOnce(.device) { tell("Problem with the recording", status.problem!) }
        } else if status.microphoneSilent, status.seconds > 5 {
            if warnOnce(.silentMicrophone) {
                warnAboutPermission("Your microphone is silent",
                                    "\(status.microphoneName) delivers no sound. The recording goes on without your side.",
                                    pane: "Privacy_Microphone")
            }
        } else if status.computerSilent, status.seconds > 20 {
            if warnOnce(.silentComputer) {
                warnAboutPermission("No computer audio so far",
                                    "If the others are already talking, allow Nota Recorder under System Audio Recording. The recording goes on.",
                                    pane: "Privacy_ScreenCapture")
            }
        }
    }

    /// End the recording and have it transcribed. `finished` is always called,
    /// also when there is nothing to stop or it is stopping already.
    public func stop(then finished: @escaping () -> Void = {}) {
        guard let session else { return finished() }
        stopHandlers.append(finished)
        guard !session.isStopping else { return }
        self.session?.isStopping = true
        closePrompt()
        session.recorder.stop { [weak self] result in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.session = nil
                self.unfinished = nil
                if case .failure(let error) = result {
                    self.tell("The recording ended early", "\(error.localizedDescription) Everything up to that point is kept.")
                }
                self.deliverPending()
                let handlers = self.stopHandlers
                self.stopHandlers = []
                handlers.forEach { $0() }
            }
        }
    }

    /// Ask with `confirm`, which may take its time, and then throw away the
    /// recording that was running when the question came up. If the call ends
    /// meanwhile, the recording waits for the answer.
    public func discard(confirm: () -> Bool) {
        guard let item = session?.item else { return }
        inQuestion = item
        let confirmed = confirm()
        if !confirmed {
            inQuestion = nil
            deliverPending()
        } else if session?.item.id == item.id {
            // Stays in question until it is gone, so it cannot be sent.
            stop { [weak self] in self?.drop(item) }
        } else {
            drop(item)
        }
    }

    private func drop(_ item: Outbox.Item) {
        outbox.discard(item)
        inQuestion = nil
        deliverPending()
    }

    // MARK: - Delivery

    private var waiting: [Outbox.Item] {
        outbox.pending().filter { $0.id != unfinished?.id && $0.id != inQuestion?.id }
    }
    public var undelivered: Int { waiting.count }

    public func retryDelivery() {
        refused = []
        deliverPending()
    }

    /// Send what is waiting, one after the other; also what was left over from
    /// last time. Keeps trying while the server is away.
    public func deliverPending() {
        guard delivery == nil else { return }
        delivery = Task {
            while let item = waiting.first(where: { !refused.contains($0.id) }) {
                activity = "Sending recording…"
                guard await environment.ensureServerRuns() else {
                    activity = "Waiting for Nota.ai to run"
                    await environment.sleep(30)
                    continue
                }
                // While waiting, the user may have thrown it away.
                guard waiting.contains(where: { $0.id == item.id }) else { continue }
                do {
                    if case .accepted(let id) = try await outbox.deliver(item, to: environment.client) {
                        Task { await follow(id, item.title) }
                    }
                } catch NotaClient.Failure.unreachable {
                    await environment.sleep(5)
                } catch {
                    refused.insert(item.id)
                    tell("The recording could not be transcribed", "\(error.localizedDescription) It is kept; try again from the menu.")
                }
            }
            activity = ""
            delivery = nil
        }
    }

    private func follow(_ id: String, _ title: String) async {
        defer { if delivery == nil { activity = "" } }
        var failures = 0
        while failures < 100 {   // some minutes: a server that is restarted
            await environment.sleep(3)
            switch await environment.client.progress(of: id) {
            case .running:
                failures = 0
                if delivery == nil { activity = "Transcribing…" }
            case .unreachable:
                failures += 1
            case .failed(let reason):
                return tell("The transcription failed", reason)
            case .interrupted:
                return tell("The transcription was interrupted", "Nota.ai was stopped. It keeps the audio in ~/.transcribe/failed.")
            case .done:
                return present(Prompt(
                    symbol: "text.quote", title: "\(title): transcript", text: "The recording has been transcribed.",
                    primary: .init(title: "Open") { [environment] in environment.open(environment.client.transcriptURL(id)) },
                    expiresAfter: 60))
            }
        }
        tell("Nota.ai does not answer", "The recording was handed over, but it is not known whether it has been transcribed.")
    }

    public func openNota() {
        Task {
            activity = "Starting Nota.ai…"
            let running = await environment.ensureServerRuns()
            activity = ""
            if running { environment.open(environment.client.baseURL) }
            else { tell("Nota.ai did not start", "See ~/.transcribe/server.log for the reason.") }
        }
    }

    // MARK: - Prompts

    private func present(_ prompt: Prompt) {
        if prompt.kind == .news, showing == .question {
            heldBack = prompt
            return
        }
        showing = prompt.kind
        environment.prompts.show(prompt) { [weak self] answer in
            guard let self else { return }
            self.showing = nil
            switch answer {
            case .primary:   prompt.primary.run()
            case .secondary: prompt.secondary?.run()
            case .dismissed: prompt.dismissed()
            }
            self.showHeldBack()
        }
    }

    private func closePrompt() {
        environment.prompts.close()
        showing = nil
        showHeldBack()
    }

    private func showHeldBack() {
        guard showing == nil, let next = heldBack else { return }
        heldBack = nil
        present(next)
    }

    private func tell(_ title: String, _ text: String) { present(Prompt(title: title, text: text)) }

    private func warnAboutPermission(_ title: String, _ text: String, pane: String) {
        present(Prompt(
            title: title, text: text,
            primary: .init(title: "Open Settings") { [environment] in
                environment.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)")!)
            },
            secondary: .init(title: "OK") {}))
    }
}
