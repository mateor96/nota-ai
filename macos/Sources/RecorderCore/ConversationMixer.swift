import Foundation

/// The sample format of a recording, and how the two sides of a call share it.
public enum RecordingFormat {
    public static let sampleRate = 24_000.0

    /// A call is stored as stereo, but not with one side per ear: that is
    /// tiring to listen back to. Each side leaks into the other channel by
    /// this factor instead. The mix is linear, so app/call_audio.py can undo
    /// it to get the two sides back, but for what the compression lost.
    ///
    ///     left  = (microphone + bleed * computer) / (1 + bleed)
    ///     right = (bleed * microphone + computer) / (1 + bleed)
    ///
    /// Changing this value requires the same change in app/call_audio.py.
    public static let bleed: Float = 0.6
}

/// One audio source laid out on the recording's time axis.
///
/// Sources run on their own clocks, start at different moments and drop out
/// when a headset connects. So samples are placed by the host time they were
/// captured at, never by how many arrived before them.
struct TimelineTrack {
    private let rate: Double
    private let tolerance: Int
    private var pending: [Float] = []
    /// Absolute frame index of `pending.first`.
    private var head = 0
    var end: Int { head + pending.count }

    init(rate: Double, toleranceSeconds: Double) {
        self.rate = rate
        self.tolerance = Int(toleranceSeconds * rate)
    }

    /// `seconds` is the capture time of the first sample, from the start of the recording.
    mutating func append(_ samples: [Float], at seconds: Double) {
        let offset = Int((seconds * rate).rounded()) - end
        if abs(offset) <= tolerance {
            // Within the jitter of buffer timestamps and resampling: contiguous.
            pending.append(contentsOf: samples)
        } else if offset > 0 {
            pending.append(contentsOf: repeatElement(0, count: offset))
            pending.append(contentsOf: samples)
        } else {
            // Overlaps what is already there (a clock running fast, or a
            // source that was given up on and came back late).
            pending.append(contentsOf: samples.dropFirst(-offset))
        }
    }

    /// Remove and return everything before `frame`, with silence where nothing was captured.
    mutating func take(upTo frame: Int) -> [Float] {
        let wanted = max(0, frame - head)
        var out = Array(pending.prefix(wanted))
        pending.removeFirst(out.count)
        if out.count < wanted {
            out.append(contentsOf: repeatElement(0, count: wanted - out.count))
        }
        head += wanted
        return out
    }
}

/// Aligns microphone and computer audio and interleaves them as 16-bit stereo.
public struct ConversationMixer {
    public enum Side: CaseIterable, Sendable { case microphone, computer }

    /// How long a silent source may hold back the other one before the gap is
    /// written as silence.
    static let maxLagSeconds = 1.0
    static let toleranceSeconds = 0.02

    private let rate: Double
    private var microphone: TimelineTrack
    private var computer: TimelineTrack
    public private(set) var framesWritten = 0

    public init(rate: Double = RecordingFormat.sampleRate) {
        self.rate = rate
        microphone = TimelineTrack(rate: rate, toleranceSeconds: Self.toleranceSeconds)
        computer = TimelineTrack(rate: rate, toleranceSeconds: Self.toleranceSeconds)
    }

    public mutating func append(_ samples: [Float], to side: Side, at seconds: Double) {
        switch side {
        case .microphone: microphone.append(samples, at: seconds)
        case .computer:   computer.append(samples, at: seconds)
        }
    }

    /// The part of the recording that is complete at time `now`.
    public mutating func drain(now: Double) -> [Int16] {
        let overdue = Int((now - Self.maxLagSeconds) * rate)
        return take(upTo: max(min(microphone.end, computer.end), overdue))
    }

    /// Everything captured, for the end of the recording.
    public mutating func finish() -> [Int16] {
        take(upTo: max(microphone.end, computer.end))
    }

    private mutating func take(upTo frame: Int) -> [Int16] {
        guard frame > framesWritten else { return [] }
        let mic = microphone.take(upTo: frame)
        let system = computer.take(upTo: frame)
        framesWritten = frame

        let bleed = RecordingFormat.bleed
        let scale = Float(Int16.max) / (1 + bleed)
        var out = [Int16]()
        out.reserveCapacity(mic.count * 2)
        for (m, s) in zip(mic, system) {
            let m = max(-1, min(1, m)), s = max(-1, min(1, s))
            out.append(Int16((m + bleed * s) * scale))
            out.append(Int16((bleed * m + s) * scale))
        }
        return out
    }
}
