import CoreAudio
import Foundation
import Testing
@testable import RecorderCore

/// Shows prompts to the test instead of the user. Like the real panel it holds
/// one at a time, and closing it from outside is no answer.
@MainActor
private final class FakePrompts: PromptPresenter {
    private(set) var current: Prompt?
    private(set) var shown: [String] = []
    private(set) var titles: [String] = []   // set in place
    private var answered: (@MainActor (PromptAnswer) -> Void)?

    func show(_ prompt: Prompt, answered: @escaping @MainActor (PromptAnswer) -> Void) {
        current = prompt
        shown.append(prompt.title)
        self.answered = answered
    }
    func update(title: String) { titles.append(title) }
    func close() { current = nil; answered = nil }

    func answer(_ answer: PromptAnswer) {
        let answered = self.answered
        close()
        answered?(answer)
    }
}

/// Starts and stops when the test says so.
private final class FakeRecorder: Recorder {
    let onStatus: (ConversationRecorder.Status) -> Void
    private(set) var started: ((Error?) -> Void)?
    private(set) var stopped: ((Result<Double, Error>) -> Void)?
    private(set) var stops = 0

    init(onStatus: @escaping (ConversationRecorder.Status) -> Void) { self.onStatus = onStatus }
    func start(completion: @escaping (Error?) -> Void) { started = completion }
    func stop(completion: @escaping (Result<Double, Error>) -> Void) { stops += 1; stopped = completion }
}

/// Time passes only when the test lets it.
@MainActor
private final class FakeClock {
    private var sleepers: [CheckedContinuation<Void, Never>] = []
    var isWaited: Bool { !sleepers.isEmpty }
    func sleep() async { await withCheckedContinuation { sleepers.append($0) } }
    func advance() {
        let due = sleepers
        sleepers = []
        due.forEach { $0.resume() }
    }
}

private struct Broken: LocalizedError { var errorDescription: String? { "The disk is full." } }

@MainActor
@Suite final class RecorderControllerTests {
    private let folder = FileManager.default.temporaryDirectory.appending(path: "nota-tests-\(UUID().uuidString)")
    private let prompts = FakePrompts()
    private let clock = FakeClock()
    private var recorders: [FakeRecorder] = []
    private var opened: [URL] = []
    private var microphoneAllowed = true
    private var serverRuns = true
    private var detects = true
    private var automatic: Set<String> = []
    private var controller: RecorderController!
    private var now = 0.0

    /// What the server says; read on another thread.
    private final class Server: @unchecked Sendable {
        private let lock = NSLock()
        private var _uploads: [String] = [], _jobs = #"{"jobs":[]}"#, _archived = false, _refusal: String?, _away = false
        private func locked<T>(_ body: () -> T) -> T { lock.withLock(body) }
        var uploads: [String] { get { locked { _uploads } } set { locked { _uploads = newValue } } }
        var jobs: String { get { locked { _jobs } } set { locked { _jobs = newValue } } }
        var archived: Bool { get { locked { _archived } } set { locked { _archived = newValue } } }
        var refusal: String? { get { locked { _refusal } } set { locked { _refusal = newValue } } }
        var away: Bool { get { locked { _away } } set { locked { _away = newValue } } }

        func answer(_ request: URLRequest, _ body: Data) throws -> (Int, String) {
            if away { throw URLError(.cannotConnectToHost) }
            switch request.url!.path() {
            case "/transcribe":
                if let refusal { return (413, #"{"error":"\#(refusal)"}"#) }
                let head = String(decoding: body.prefix(300), as: UTF8.self)
                uploads.append(String(head.split(separator: "filename=\"")[1].split(separator: "\"")[0]))
                return (200, #"{"job_id":"job-1"}"#)
            case "/jobs": return (200, jobs)
            default:      return archived ? (200, "{}") : (404, #"{"error":"not found"}"#)
            }
        }
        func setJob(_ status: String, error: String? = nil) {
            jobs = #"{"jobs":[{"id":"job-1","status":"\#(status)","error":\#(error.map { "\"\($0)\"" } ?? "null")}]}"#
        }
    }
    private let server = Server()
    private let outbox: Outbox

    init() throws {
        outbox = try Outbox(folder: folder)
        controller = RecorderController(.init(
            client: StubServer.client { [server] in try server.answer($0, $1) },
            outbox: outbox, prompts: prompts,
            makeRecorder: { [unowned self] url, _, onStatus in
                let writer = try WavWriter(url: url)   // half a second of something
                try writer.append((0..<24_000).map { Int16($0 % 2000) })
                try writer.close()
                recorders.append(FakeRecorder(onStatus: onStatus))
                return recorders.last!
            },
            requestMicrophone: { [unowned self] in $0(microphoneAllowed) },
            ensureServerRuns: { [unowned self] in serverRuns },
            detectsCalls: { [unowned self] in detects },
            recordsAutomatically: { [unowned self] in automatic.contains($0.id) },
            open: { [unowned self] in opened.append($0) },
            sleep: { [clock] _ in await clock.sleep() }))
    }
    deinit { try? FileManager.default.removeItem(at: folder) }

    // MARK: Helpers

    private let zoom = AudioProcess(bundleID: "us.zoom.xos", usesMicrophone: true, playsAudio: true)
    private let browser = AudioProcess(bundleID: "com.google.Chrome.helper", usesMicrophone: true, playsAudio: true)
    private let browserSound = AudioProcess(bundleID: "com.google.Chrome.helper", usesMicrophone: false, playsAudio: true)

    private func pass(_ seconds: Int, _ processes: AudioProcess...) {
        for _ in 0..<seconds { now += 1; controller.update(processes, at: now) }
    }
    private func status(_ change: (inout ConversationRecorder.Status) -> Void) {
        var status = ConversationRecorder.Status()
        status.microphoneSilent = false
        status.computerSilent = false
        change(&status)
        recorders.last!.onStatus(status)
    }
    /// Wait for what runs in the background.
    private func eventually(_ condition: () -> Bool, _ location: SourceLocation = #_sourceLocation) async {
        for _ in 0..<1000 where !condition() { try? await Task.sleep(for: .milliseconds(5)) }
        #expect(condition(), sourceLocation: location)
    }
    /// Let everything that could still happen happen.
    private func settle() async { try? await Task.sleep(for: .milliseconds(100)) }

    private func recordZoom() {
        pass(5, zoom)
        prompts.answer(.primary)
        recorders.last!.started!(nil)
    }
    private func finishStopping() { recorders.last!.stopped!(.success(60)) }

    // MARK: A call from beginning to end

    @Test func recordsACallFromQuestionToTranscript() async {
        pass(5, zoom)
        #expect(prompts.current?.title == "Zoom call")
        #expect(prompts.current?.offersConsentNotice == true)
        #expect(recorders.isEmpty)   // nothing before the user says so

        prompts.answer(.primary)
        recorders[0].started!(nil)
        #expect(controller.session?.app?.id == "zoom")

        server.setJob("running")
        pass(20)
        #expect(recorders[0].stops == 1)
        finishStopping()
        #expect(controller.session == nil)
        await eventually { server.uploads.count == 1 && clock.isWaited }
        #expect(server.uploads[0].hasPrefix("Zoom call "))

        server.setJob("done")
        clock.advance()
        await eventually { prompts.current?.title == "Zoom call: transcript" }
        prompts.answer(.primary)
        #expect(opened.first?.absoluteString.hasSuffix("/#entry=job-1") == true)
        #expect(outbox.pending() == [])
    }

    @Test func theQuestionGoesAwayWithTheCall() {
        pass(5, zoom)
        pass(20)
        #expect(prompts.current == nil)
        #expect(recorders.isEmpty)
    }

    @Test func notNowMeansNotForThisCall() {
        pass(5, zoom)
        prompts.answer(.secondary)
        pass(600, zoom)
        #expect(prompts.shown.count == 1)
        #expect(recorders.isEmpty)
    }

    @Test func staysQuietWhenDetectionIsOff() {
        detects = false
        automatic = ["zoom"]
        pass(60, zoom)
        #expect(prompts.shown.isEmpty && recorders.isEmpty)
    }

    // MARK: Without asking

    @Test func automaticRecordingStartsAfterTheCountdown() async {
        automatic = ["zoom"]
        pass(5, zoom)
        for _ in 0..<5 {
            #expect(recorders.isEmpty)
            await eventually { clock.isWaited }
            clock.advance()
        }
        await eventually { recorders.count == 1 }
        // One panel counting down: a new one each second would swallow clicks.
        #expect(prompts.shown.count == 1)
        #expect(prompts.titles.map { $0.suffix(3) } == ["5 s", "4 s", "3 s", "2 s", "1 s"])
    }

    @Test(arguments: [PromptAnswer.secondary, .dismissed])
    func theCountdownCanBeCancelled(by answer: PromptAnswer) async {
        automatic = ["zoom"]
        pass(5, zoom)
        await eventually { clock.isWaited }
        prompts.answer(answer)
        for _ in 0..<6 { clock.advance(); await settle() }
        #expect(recorders.isEmpty)
        #expect(!controller.isStarting)
    }

    @Test func hangingUpCancelsTheCountdown() async {
        automatic = ["zoom"]
        pass(5, zoom)
        await eventually { clock.isWaited }
        pass(20)
        for _ in 0..<6 { clock.advance(); await settle() }
        #expect(recorders.isEmpty)
        #expect(prompts.current == nil)
    }

    // MARK: Things that happen while it starts

    @Test func aCallThatEndsDuringTheStartIsStopped() {
        pass(5, zoom)
        prompts.answer(.primary)
        pass(20)   // hung up while macOS' permission dialog was open
        recorders[0].started!(nil)
        #expect(recorders[0].stops == 1)
    }

    @Test func aCallThatBeginsDuringAManualStartIsAttached() {
        controller.start()
        pass(5, zoom)
        #expect(prompts.shown.isEmpty)
        recorders[0].started!(nil)
        #expect(controller.session?.app?.id == "zoom")
        pass(20)
        #expect(recorders[0].stops == 1)
    }

    @Test func aCallLongIntoAManualRecordingDoesNotEndIt() {
        controller.start()
        recorders[0].started!(nil)
        status { $0.seconds = 600 }
        pass(5, zoom)
        pass(20)
        #expect(recorders[0].stops == 0)
    }

    @Test func aFailedStartLeavesNothingBehind() async {
        pass(5, zoom)
        prompts.answer(.primary)
        recorders[0].started!(Broken())
        #expect(prompts.current?.title == "The recording could not start")
        #expect(controller.session == nil && !controller.isStarting)
        #expect(outbox.pending() == [])
    }

    @Test func withoutMicrophonePermissionNothingStarts() {
        microphoneAllowed = false
        controller.start()
        #expect(recorders.isEmpty && !controller.isStarting)
        prompts.answer(.primary)
        #expect(opened.first?.absoluteString.hasSuffix("Privacy_Microphone") == true)
    }

    // MARK: Is the call over?

    @Test func asksWhetherABrowserCallIsOver() {
        pass(5, browser)
        prompts.answer(.primary)
        recorders[0].started!(nil)
        pass(50, browserSound)
        #expect(prompts.current?.title == "Is the call over?")
        #expect(recorders[0].stops == 0)

        prompts.answer(.secondary)   // keep recording
        pass(1000, browserSound)
        #expect(recorders[0].stops == 0)
        pass(20)
        #expect(recorders[0].stops == 1)
    }

    @Test func theQuestionIsWithdrawnWhenTheMicrophoneIsBack() {
        pass(5, browser)
        prompts.answer(.primary)
        recorders[0].started!(nil)
        pass(50, browserSound)
        pass(1, browser)
        #expect(prompts.current == nil)
        #expect(recorders[0].stops == 0)
    }

    @Test func withoutAnAnswerABrowserRecordingEnds() {
        pass(5, browser)
        prompts.answer(.primary)
        recorders[0].started!(nil)
        pass(301, browserSound)
        #expect(recorders[0].stops == 1)
        #expect(prompts.current == nil)
    }

    // MARK: Warnings

    @Test func eachKindOfProblemIsReportedOnce() {
        recordZoom()
        for _ in 0..<3 { status { $0.seconds = 6; $0.microphoneSilent = true } }
        #expect(prompts.shown.suffix(1) == ["Your microphone is silent"])
        for _ in 0..<3 { status { $0.seconds = 21; $0.computerSilent = true } }
        #expect(prompts.shown.suffix(1) == ["No computer audio so far"])
        for _ in 0..<3 { status { $0.seconds = 30; $0.problem = "The microphone is not available." } }
        #expect(prompts.shown.suffix(1) == ["Problem with the recording"])
        #expect(prompts.shown.count == 4)   // with the question at the beginning
        #expect(recorders[0].stops == 0)
    }

    @Test func aFullDiskEndsTheRecordingAndSaysSoDespiteEarlierWarnings() async {
        recordZoom()
        status { $0.seconds = 6; $0.microphoneSilent = true }
        for _ in 0..<3 { status { $0.seconds = 60; $0.cannotSave = true } }
        #expect(recorders[0].stops == 1)
        recorders[0].stopped!(.failure(Broken()))
        #expect(prompts.current?.title == "The recording ended early")
        #expect(prompts.current?.text.contains("The disk is full.") == true)
        await eventually { server.uploads.count == 1 }   // what there is of it
    }

    // MARK: Stopping

    @Test func everyoneWaitingForTheStopIsTold() {
        recordZoom()
        var told: [String] = []
        controller.stop { told.append("menu") }
        controller.stop { told.append("quit") }   // e.g. ⌘Q while it stops
        #expect(recorders[0].stops == 1)
        #expect(told == [])
        finishStopping()
        #expect(told == ["menu", "quit"])
        controller.stop { told.append("nothing to stop") }
        #expect(told.count == 3)
    }

    // MARK: Discarding

    @Test func discardingDeletesAndSendsNothing() async {
        recordZoom()
        controller.discard { true }
        finishStopping()
        await settle()
        #expect(outbox.pending() == [])
        #expect(server.uploads == [])
    }

    @Test func aRecordingThatEndsDuringTheQuestionWaitsForTheAnswer() async {
        recordZoom()
        controller.discard {
            pass(20)   // hung up while the alert was open
            finishStopping()
            #expect(controller.undelivered == 0)
            return true
        }
        await settle()
        #expect(server.uploads == [])
        #expect(outbox.pending() == [])
    }

    @Test func aRecordingThatIsKeptAfterAllIsSent() async {
        recordZoom()
        controller.discard {
            pass(20)
            finishStopping()
            return false
        }
        await eventually { server.uploads.count == 1 }
    }

    @Test func discardingNeverHitsTheNextRecording() async throws {
        recordZoom()
        let first = try #require(controller.session?.item)
        controller.discard {
            pass(20)
            finishStopping()
            recordZoom()   // the next call, still the same open alert
            return true
        }
        await settle()
        let second = try #require(controller.session?.item)
        #expect(second.id != first.id)
        #expect(recorders[1].stops == 0)
        #expect(outbox.pending() == [second])
    }

    // MARK: Delivery

    @Test func aRunningRecordingIsNotSent() async throws {
        let old = try outbox.begin(title: "Left over", at: .distantPast)
        let writer = try WavWriter(url: old.wav)
        try writer.append([Int16](repeating: 5, count: 48_000))
        try writer.close()
        recordZoom()
        controller.deliverPending()
        await eventually { server.uploads.count == 1 && controller.activity != "Sending recording…" }
        #expect(server.uploads[0].hasPrefix("Left over"))
        #expect(outbox.pending().map(\.title) == ["Zoom call"])
    }

    @Test func triesAgainWhenTheServerIsBack() async {
        serverRuns = false
        recordZoom()
        controller.stop()
        finishStopping()
        await eventually { controller.activity == "Waiting for Nota.ai to run" && clock.isWaited }
        #expect(controller.undelivered == 1)
        serverRuns = true
        clock.advance()
        await eventually { server.uploads.count == 1 }
    }

    @Test func aRefusedRecordingIsKeptAndSentAgainOnlyOnRequest() async {
        server.refusal = "file too large"
        recordZoom()
        controller.stop()
        finishStopping()
        await eventually { prompts.current?.title == "The recording could not be transcribed" }
        #expect(prompts.current?.text.contains("file too large") == true)
        await eventually { controller.activity == "" }
        server.refusal = nil
        controller.deliverPending()
        await settle()
        #expect(server.uploads == [])
        #expect(controller.undelivered == 1)
        controller.retryDelivery()
        await eventually { server.uploads.count == 1 }
    }

    // MARK: Following the transcription

    /// Deliver a recording and stop at the first look at its progress.
    private func deliver() async {
        recordZoom()
        controller.stop()
        finishStopping()
        await eventually { server.uploads.count == 1 && clock.isWaited }
    }

    @Test func reportsAFailedTranscription() async {
        await deliver()
        server.setJob("error", error: "no speech")
        clock.advance()
        await eventually { prompts.current?.title == "The transcription failed" }
        #expect(prompts.current?.text == "no speech")
    }

    @Test func aVanishedJobIsNotReportedAsTranscribed() async {
        await deliver()
        clock.advance()   // neither among the jobs nor in the archive
        await eventually { prompts.current?.title == "The transcription was interrupted" }
        #expect(!prompts.shown.contains("Zoom call: transcript"))
    }

    @Test func aJobOnlyTheArchiveRemembersIsDone() async {
        await deliver()
        server.archived = true
        clock.advance()
        await eventually { prompts.current?.title == "Zoom call: transcript" }
    }

    @Test func waitsForAServerThatIsAwayForAWhile() async {
        await deliver()
        server.away = true
        let before = prompts.shown.count
        for _ in 0..<5 {
            clock.advance()
            await eventually { clock.isWaited }
        }
        #expect(prompts.shown.count == before)
        server.away = false
        server.setJob("done")
        clock.advance()
        await eventually { prompts.current?.title == "Zoom call: transcript" }
    }

    @Test func newsWaitsForAnOpenQuestion() async {
        await deliver()
        pass(20)          // the first call is over for the detector as well
        pass(5, browser)  // the next one begins
        #expect(prompts.current?.title == "Browser call")
        server.setJob("done")
        clock.advance()
        await eventually { controller.activity == "" && !clock.isWaited }
        await settle()
        #expect(prompts.current?.title == "Browser call")
        prompts.answer(.secondary)
        #expect(prompts.current?.title == "Zoom call: transcript")
    }

    // MARK: Asking by hand

    @Test func theLinkOnlyAsks() {
        controller.ask()
        #expect(prompts.current?.title == "Record a call")
        #expect(recorders.isEmpty)
        prompts.answer(.primary)
        recorders[0].started!(nil)
        controller.ask()   // already recording
        #expect(prompts.current == nil)
    }
}
