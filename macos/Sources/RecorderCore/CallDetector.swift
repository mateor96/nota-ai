import Foundation

/// An app people make calls with, recognised by the bundle ids of its processes.
public struct CallApp: Equatable, Hashable, Identifiable, Sendable {
    public let id: String
    public let name: String
    let bundlePrefixes: [String]
    /// Browsers and messengers also open the microphone for dictation or a
    /// voice message. In a call they play audio at the same time.
    let mustPlayAudio: Bool
    /// Audio from this app need not be the call: it may be another tab.
    let playsOtherAudio: Bool

    init(id: String, name: String, bundlePrefixes: [String], mustPlayAudio: Bool, playsOtherAudio: Bool = false) {
        self.id = id
        self.name = name
        self.bundlePrefixes = bundlePrefixes
        self.mustPlayAudio = mustPlayAudio
        self.playsOtherAudio = playsOtherAudio
    }

    public func owns(_ process: AudioProcess) -> Bool {
        // Whole components only: "com.apple.Safari" is not "com.apple.SafariX".
        bundlePrefixes.contains { process.bundleID == $0 || process.bundleID.hasPrefix($0 + ".") }
    }

    public static let known: [CallApp] = [
        CallApp(id: "zoom", name: "Zoom", bundlePrefixes: ["us.zoom"], mustPlayAudio: false),
        CallApp(id: "teams", name: "Teams", bundlePrefixes: ["com.microsoft.teams", "com.microsoft.teams2"], mustPlayAudio: false),
        CallApp(id: "webex", name: "Webex", bundlePrefixes: ["Cisco-Systems.Spark", "com.webex", "com.cisco.webexmeetingsapp"], mustPlayAudio: false),
        // FaceTime and iPhone calls run in a system service.
        CallApp(id: "facetime", name: "FaceTime", bundlePrefixes: ["com.apple.FaceTime", "com.apple.avconferenced"], mustPlayAudio: false),
        CallApp(id: "slack", name: "Slack", bundlePrefixes: ["com.tinyspeck.slackmacgap"], mustPlayAudio: true),
        CallApp(id: "discord", name: "Discord", bundlePrefixes: ["com.hnc.Discord"], mustPlayAudio: true),
        CallApp(id: "whatsapp", name: "WhatsApp", bundlePrefixes: ["net.whatsapp.WhatsApp"], mustPlayAudio: true),
        CallApp(id: "signal", name: "Signal", bundlePrefixes: ["org.whispersystems.signal-desktop"], mustPlayAudio: true),
        CallApp(id: "browser", name: "Browser", bundlePrefixes: [
            "com.google.Chrome", "com.apple.Safari", "com.apple.WebKit", "org.mozilla.firefox",
            "com.microsoft.edgemac", "com.brave.Browser", "company.thebrowser", "com.vivaldi.Vivaldi",
            "com.operasoftware.Opera", "ai.perplexity.comet",
        ], mustPlayAudio: true, playsOtherAudio: true),
    ]
}

/// Decides from the audio activity of processes when a call begins and ends.
public struct CallDetector {
    public enum Event: Equatable, Sendable {
        case started(CallApp)
        /// The microphone was released, but the app still plays audio that may
        /// or may not be the call. Followed by `ended` unless `keepCurrent` is
        /// called or the microphone comes back.
        case perhapsEnded(CallApp)
        /// The microphone is back after `perhapsEnded`: it was only muted.
        case resumed(CallApp)
        case ended(CallApp)
    }

    /// The microphone has to be in use this long: skips device tests and the
    /// short bursts when an app starts.
    static let startAfter = 3.0
    /// Both directions quiet this long is a hang-up, not a reconnect.
    static let endAfter = 15.0
    /// Some apps release the microphone when muted, so audio alone keeps a
    /// call alive. In a browser it may as well be a video in another tab: say
    /// so after the first of these times, and take it as the end after the second.
    static let doubtAfter = 45.0
    static let giveUpAfter = 300.0

    private enum State {
        case idle
        case candidate(CallApp, since: Double)
        case inCall(InCall)
    }

    private struct InCall {
        let app: CallApp
        var lastMicrophone: Double
        var lastActivity: Double
        var isDoubtful = false
        var isConfirmed = false
    }

    private var state = State.idle
    private let apps: [CallApp]

    public init(apps: [CallApp] = CallApp.known) { self.apps = apps }

    /// The call in progress, if any.
    public var current: CallApp? {
        if case .inCall(let call) = state { return call.app }
        return nil
    }

    /// The user says the call is still going on: from now on it ends only when
    /// the app goes quiet.
    public mutating func keepCurrent() {
        guard case .inCall(var call) = state else { return }
        call.isConfirmed = true
        state = .inCall(call)
    }

    /// Call regularly with the active processes; `now` is any monotonic clock in seconds.
    public mutating func update(_ processes: [AudioProcess], at now: Double) -> Event? {
        switch state {
        case .idle:
            if let app = apps.first(where: { looksLikeCall($0, processes) }) { state = .candidate(app, since: now) }
            return nil

        case .candidate(let app, let since):
            guard looksLikeCall(app, processes) else {
                state = .idle
                return nil
            }
            guard now - since >= Self.startAfter else { return nil }
            state = .inCall(InCall(app: app, lastMicrophone: now, lastActivity: now))
            return .started(app)

        case .inCall(var call):
            let own = processes.filter(call.app.owns)
            var resumes = false
            if own.contains(where: \.usesMicrophone) {
                resumes = call.isDoubtful
                call.lastMicrophone = now
                call.isDoubtful = false
                call.isConfirmed = false
            }
            if !own.isEmpty { call.lastActivity = now }

            let muted = now - call.lastMicrophone
            let unsure = call.app.playsOtherAudio && !call.isConfirmed
            if now - call.lastActivity >= Self.endAfter || (unsure && muted >= Self.giveUpAfter) {
                state = .idle
                return .ended(call.app)
            }
            let raisesDoubt = unsure && muted >= Self.doubtAfter && !call.isDoubtful
            if raisesDoubt { call.isDoubtful = true }
            state = .inCall(call)
            return resumes ? .resumed(call.app) : raisesDoubt ? .perhapsEnded(call.app) : nil
        }
    }

    private func looksLikeCall(_ app: CallApp, _ processes: [AudioProcess]) -> Bool {
        let own = processes.filter(app.owns)
        return own.contains(where: \.usesMicrophone) && (!app.mustPlayAudio || own.contains(where: \.playsAudio))
    }
}
