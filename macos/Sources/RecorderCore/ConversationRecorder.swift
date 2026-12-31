import AVFoundation
import CoreAudio
import Foundation

/// Records microphone and computer audio into one WAV file.
///
/// Devices come and go during a call. Whatever breaks is rebuilt while the
/// recording goes on; the time in between is silence on that side only.
///
/// Two queues, and the split matters. Audio arrives on `samples`: Core Audio's
/// I/O thread waits for that queue while it holds the device's lock. Starting
/// and stopping a device needs the same lock, so that happens on `control`.
/// `control` may wait for `samples`, never the other way round.
public final class ConversationRecorder {
    public struct Status: Equatable, Sendable {
        public var seconds = 0.0
        public var microphoneName = ""
        /// Peak since the last status, 0...1.
        public var microphonePeak: Float = 0
        public var computerPeak: Float = 0
        /// Nothing but digital silence so far. macOS reports a missing
        /// permission this way, not as an error.
        public var microphoneSilent = true
        public var computerSilent = true
        public var problem: String?
        /// Writing failed, e.g. because the disk is full. Nothing more is recorded.
        public var cannotSave = false
        /// How often a source had to be rebuilt.
        public var restarts = 0

        public init() {}
    }

    private typealias Side = ConversationMixer.Side

    private let samples = DispatchQueue(label: "ai.nota.recorder.samples", qos: .userInitiated)
    private let control = DispatchQueue(label: "ai.nota.recorder.control", qos: .userInitiated)
    private let callProcesses: () -> [AudioObjectID]
    private let onStatus: (Status) -> Void
    private let startedAt = ConversationRecorder.now

    // On `samples`.
    private let writer: WavWriter
    private var mixer = ConversationMixer()
    private var status = Status()
    private var lastBuffer: [Side: Double] = [:]
    private var writeError: Error?
    private var finished = false

    // On `control`.
    private var microphone: DeviceCapture?
    /// The microphone we want, which may not be the one we got.
    private var microphoneTarget: AudioObjectID?
    private var computer: DeviceCapture?
    private var tap: ComputerAudioTap?
    private var retryAt: [Side: Double] = [:]
    private var timer: DispatchSourceTimer?
    private var stopped = false

    /// How long a source may deliver nothing before it is rebuilt.
    private static let stallSeconds = 3.0
    private static let retrySeconds = 2.0

    private static var now: Double { AVAudioTime.seconds(forHostTime: mach_absolute_time()) }

    /// `callProcesses` names the audio processes of the current call, to pick
    /// their microphone. `onStatus` is called twice a second on the main queue.
    public init(
        url: URL,
        callProcesses: @escaping () -> [AudioObjectID] = { [] },
        onStatus: @escaping (Status) -> Void
    ) throws {
        writer = try WavWriter(url: url)
        self.callProcesses = callProcesses
        self.onStatus = onStatus
    }

    /// Open both sides and begin. Both have to work: better no recording than
    /// one that turns out to be half a conversation. On failure the file is
    /// removed. The first call ever waits for the user to answer macOS'
    /// permission dialog, so this does not block; `completion` runs on the main queue.
    public func start(completion: @escaping (Error?) -> Void) {
        control.async { [self] in
            var failure: Error?
            do {
                try openMicrophone()
                try openComputer()
                let timer = DispatchSource.makeTimerSource(queue: control)
                timer.schedule(deadline: .now() + 0.5, repeating: 0.5)
                timer.setEventHandler { [weak self] in self?.tick() }
                timer.resume()
                self.timer = timer
            } catch {
                failure = error
                shutDown()
                try? FileManager.default.removeItem(at: writer.url)
            }
            DispatchQueue.main.async { completion(failure) }
        }
    }

    /// End the recording. `completion` gets its length in seconds on the main
    /// queue. Even after an error the file holds everything up to that point.
    public func stop(completion: @escaping (Result<Double, Error>) -> Void) {
        control.async { [self] in
            shutDown()
            let result: Result<Double, Error> = samples.sync {
                if let writeError { return .failure(writeError) }
                return .success(writer.duration)
            }
            DispatchQueue.main.async { completion(result) }
        }
    }

    // MARK: - Sources (on `control`)

    private func openMicrophone() throws {
        // The one the call uses, so that both hear the same thing. If that one
        // cannot be opened, any microphone is better than none.
        let inCall = Microphones.inUse(by: callProcesses()), standard = Microphones.defaultInput
        microphoneTarget = inCall ?? standard
        var failure: Error = CoreAudioError(operation: "Finding a microphone", status: kAudioHardwareBadDeviceError)
        for device in [inCall, standard].compactMap({ $0 }) {
            do {
                microphone = try capture(device, as: .microphone)
                let name = Microphones.name(of: device)
                samples.sync { status.microphoneName = name }
                return
            } catch { failure = error }
        }
        throw failure
    }

    private func openComputer() throws {
        let tap = try ComputerAudioTap()
        computer = try capture(tap.device, as: .computer)
        self.tap = tap
    }

    private func capture(_ device: AudioObjectID, as side: Side) throws -> DeviceCapture {
        let capture = try DeviceCapture(device: device, samples: samples, control: control) { [weak self] buffer, seconds in
            self?.receive(buffer, from: side, at: seconds)
        } onInvalidated: { [weak self] in
            self?.reopen(side)
        }
        samples.sync { lastBuffer[side] = Self.now }
        return capture
    }

    private func close(_ side: Side) {
        switch side {
        case .microphone:
            microphone?.stop()
            microphone = nil
        case .computer:
            computer?.stop()
            computer = nil
            tap?.destroy()
            tap = nil
        }
    }

    private func reopen(_ side: Side) {
        guard !stopped else { return }
        samples.sync { status.restarts += 1 }
        close(side)
        do {
            switch side {
            case .microphone: try openMicrophone()
            case .computer:   try openComputer()
            }
            retryAt[side] = nil
        } catch {
            close(side)
            retryAt[side] = Self.now + Self.retrySeconds
        }
    }

    private func shutDown() {
        guard !stopped else { return }
        stopped = true
        timer?.cancel()
        Side.allCases.forEach(close)
        samples.sync {
            write(mixer.finish())
            finished = true
            do { try writer.close() } catch { writeError = writeError ?? error }
        }
    }

    private func tick() {
        guard !stopped else { return }
        let now = Self.now
        let lastBuffer = samples.sync {
            write(mixer.drain(now: now - startedAt))
            return self.lastBuffer
        }
        for side in Side.allCases {
            if let due = retryAt[side] {
                if now >= due { reopen(side) }
            } else if now - (lastBuffer[side] ?? now) > Self.stallSeconds {
                reopen(side)
            }
        }
        // Follow the call to another microphone, e.g. when a headset connects.
        // While it has none (some apps let go of it when muted), stay put.
        let call = callProcesses()
        let wanted = Microphones.inUse(by: call) ?? (call.isEmpty ? Microphones.defaultInput : nil)
        if microphone != nil, let wanted, wanted != microphoneTarget { reopen(.microphone) }

        let unavailable = Side.allCases.first { retryAt[$0] != nil }
        let snapshot = samples.sync {
            status.seconds = now - startedAt
            status.cannotSave = writeError != nil
            switch unavailable {
            case .microphone: status.problem = "The microphone is not available."
            case .computer:   status.problem = "The computer audio is not available."
            case nil:         status.problem = nil
            }
            defer {
                status.microphonePeak = 0
                status.computerPeak = 0
            }
            return status
        }
        DispatchQueue.main.async { [onStatus] in onStatus(snapshot) }
    }

    // MARK: - Samples (on `samples`)

    private func receive(_ buffer: [Float], from side: Side, at hostSeconds: Double) {
        guard !finished else { return }
        lastBuffer[side] = Self.now
        let peak = buffer.reduce(Float(0)) { max($0, abs($1)) }
        switch side {
        case .microphone:
            status.microphonePeak = max(status.microphonePeak, peak)
            if peak > 0 { status.microphoneSilent = false }
        case .computer:
            status.computerPeak = max(status.computerPeak, peak)
            if peak > 0 { status.computerSilent = false }
        }
        mixer.append(buffer, to: side, at: max(0, hostSeconds - startedAt))
    }

    private func write(_ frames: [Int16]) {
        guard writeError == nil else { return }
        do { try writer.append(frames) } catch { writeError = error }
    }
}
