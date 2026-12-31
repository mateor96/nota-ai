import Testing
@testable import RecorderCore

private func process(_ bundleID: String, mic: Bool, sound: Bool) -> AudioProcess {
    AudioProcess(bundleID: bundleID, usesMicrophone: mic, playsAudio: sound)
}

@Suite struct CallDetectorTests {
    var detector = CallDetector()

    /// Feed the same activity once a second for the given times.
    mutating func run(_ processes: [AudioProcess], _ seconds: ClosedRange<Int>) -> [CallDetector.Event] {
        seconds.compactMap { detector.update(processes, at: Double($0)) }
    }
    func app(_ id: String) -> CallApp { CallApp.known.first { $0.id == id }! }

    @Test(arguments: [
        ("us.zoom.xos", "zoom"), ("com.microsoft.teams2", "teams"), ("com.microsoft.teams2.modulehost", "teams"),
        ("com.apple.avconferenced", "facetime"), ("com.google.Chrome.helper", "browser"), ("com.apple.WebKit.GPU", "browser"),
    ])
    mutating func recognisesCallApps(bundleID: String, id: String) {
        #expect(run([process(bundleID, mic: true, sound: true)], 0...10) == [.started(app(id))])
        #expect(detector.current == app(id))
    }

    @Test mutating func ignoresUnknownAppsAndLookalikes() {
        let others = ["ai.nota.recorder", "com.apple.VoiceMemos", "com.apple.SafariX", "us.zoomer.app"]
        #expect(run(others.map { process($0, mic: true, sound: true) }, 0...20) == [])
    }

    @Test mutating func ignoresShortMicrophoneUse() {
        #expect(run([process("us.zoom.xos", mic: true, sound: true)], 0...2) == [])
        #expect(run([], 3...3) == [])
        #expect(run([process("us.zoom.xos", mic: true, sound: true)], 4...6) == [])
    }

    @Test mutating func browserNeedsSoundAsWell() {
        // Dictation, or recording in Nota's own Record tab.
        #expect(run([process("com.google.Chrome.helper", mic: true, sound: false)], 0...30) == [])
        // Sound and microphone may belong to different helper processes.
        let call = [process("com.google.Chrome.helper", mic: true, sound: false), process("com.google.Chrome", mic: false, sound: true)]
        #expect(run(call, 31...40) == [.started(app("browser"))])
    }

    @Test mutating func videoWithoutMicrophoneIsNoCall() {
        #expect(run([process("com.google.Chrome.helper", mic: false, sound: true)], 0...60) == [])
    }

    @Test mutating func endsAfterHangingUp() {
        _ = run([process("us.zoom.xos", mic: true, sound: true)], 0...10)
        #expect(run([], 11...24) == [])
        #expect(run([], 25...25) == [.ended(app("zoom"))])
        #expect(detector.current == nil)
    }

    @Test mutating func survivesAReconnect() {
        let call = [process("us.zoom.xos", mic: true, sound: true)]
        _ = run(call, 0...10)
        #expect(run([], 11...20) == [])
        #expect(run(call, 21...40) == [])
        #expect(detector.current == app("zoom"))
    }

    @Test mutating func survivesListeningOnMuteForAnHour() {
        _ = run([process("us.zoom.xos", mic: true, sound: true)], 0...10)
        #expect(run([process("us.zoom.xos", mic: false, sound: true)], 11...3700) == [])
        #expect(detector.current == app("zoom"))
    }

    // A browser without the microphone: muted, or a video in another tab?
    private var browserCall: [AudioProcess] { [process("com.google.Chrome.helper", mic: true, sound: true)] }
    private var browserSound: [AudioProcess] { [process("com.google.Chrome.helper", mic: false, sound: true)] }

    @Test mutating func aBrowserWithoutMicrophoneIsDoubtedFirstAndEndsLater() {
        _ = run(browserCall, 0...10)
        #expect(run(browserSound, 11...54) == [])
        #expect(run(browserSound, 55...55) == [.perhapsEnded(app("browser"))])
        #expect(run(browserSound, 56...309) == [])
        #expect(run(browserSound, 310...310) == [.ended(app("browser"))])
    }

    @Test mutating func aConfirmedBrowserCallLastsUntilItIsQuiet() {
        _ = run(browserCall, 0...10)
        _ = run(browserSound, 11...60)
        detector.keepCurrent()
        #expect(run(browserSound, 61...4000) == [])
        #expect(run([], 4001...4100) == [.ended(app("browser"))])
    }

    @Test mutating func unmutingRemovesTheDoubt() {
        _ = run(browserCall, 0...10)
        #expect(run(browserSound, 11...100) == [.perhapsEnded(app("browser"))])
        #expect(run(browserCall, 101...110) == [.resumed(app("browser"))])
        // The time counts anew from here.
        #expect(run(browserSound, 111...154) == [])
        #expect(run(browserSound, 155...155) == [.perhapsEnded(app("browser"))])
    }

    @Test mutating func staysWithTheFirstOfTwoCalls() {
        let zoom = process("us.zoom.xos", mic: true, sound: true)
        let teams = process("com.microsoft.teams2", mic: true, sound: true)
        #expect(run([teams], 0...10) == [.started(app("teams"))])
        #expect(run([zoom, teams], 11...20) == [])
        #expect(run([zoom], 21...40) == [.ended(app("teams")), .started(app("zoom"))])
    }
}
