import Testing
@testable import RecorderCore

/// The inverse of the stereo mix; app/call_audio.py does the same.
private func sides(_ stereo: [Int16]) -> (microphone: [Float], computer: [Float]) {
    let b = RecordingFormat.bleed
    var mic = [Float](), system = [Float]()
    for i in stride(from: 0, to: stereo.count, by: 2) {
        let l = Float(stereo[i]) / 32767 * (1 + b), r = Float(stereo[i + 1]) / 32767 * (1 + b)
        mic.append((l - b * r) / (1 - b * b))
        system.append((r - b * l) / (1 - b * b))
    }
    return (mic, system)
}

private func close(_ a: Float, _ b: Float) -> Bool { abs(a - b) < 0.001 }

@Suite struct ConversationMixerTests {
    // 1000 Hz keeps the numbers readable: one frame per millisecond.
    var mixer = ConversationMixer(rate: 1000)

    @Test mutating func bothSidesCanBeSeparatedAgain() {
        mixer.append([Float](repeating: 0.5, count: 100), to: .microphone, at: 0)
        mixer.append([Float](repeating: -0.25, count: 100), to: .computer, at: 0)
        let (mic, computer) = sides(mixer.finish())
        #expect(mic.count == 100)
        #expect(mic.allSatisfy { close($0, 0.5) })
        #expect(computer.allSatisfy { close($0, -0.25) })
    }

    @Test mutating func fullScaleOnBothSidesDoesNotOverflow() {
        mixer.append([1, -1, 1.2], to: .microphone, at: 0)
        mixer.append([1, -1, 1.4], to: .computer, at: 0)
        #expect(mixer.finish() == [32767, 32767, -32767, -32767, 32767, 32767])
    }

    @Test mutating func sourceThatStartsLateIsPlacedAtItsTime() {
        mixer.append([Float](repeating: 0.5, count: 200), to: .microphone, at: 0)
        mixer.append([Float](repeating: 0.5, count: 100), to: .computer, at: 0.1)
        let computer = sides(mixer.finish()).computer
        #expect(computer[..<100].allSatisfy { close($0, 0) })
        #expect(computer[100...].allSatisfy { close($0, 0.5) })
    }

    @Test mutating func timestampJitterLeavesNoGaps() {
        for i in 0..<10 {
            let jitter = i.isMultiple(of: 2) ? 0.004 : -0.004
            mixer.append([Float](repeating: 0.5, count: 50), to: .microphone, at: Double(i) * 0.05 + jitter)
        }
        let mic = sides(mixer.finish()).microphone
        #expect(mic.count == 500)
        #expect(mic.allSatisfy { close($0, 0.5) })
    }

    @Test mutating func driftingClockStaysWithinTheTolerance() {
        // A source 0.1 % fast delivers 100 100 ms-buffers of 100.1 frames.
        var count = 0
        for i in 0..<1000 {
            let frames = i % 10 == 0 ? 101 : 100
            mixer.append([Float](repeating: 0.5, count: frames), to: .microphone, at: Double(i) * 0.1)
            count += frames
        }
        let written = mixer.finish().count / 2
        #expect(count == 100_100)
        #expect(abs(written - 100_000) <= 21)
    }

    @Test mutating func deadSourceDoesNotHoldBackTheOther() {
        mixer.append([Float](repeating: 0.5, count: 5000), to: .microphone, at: 0)
        #expect(mixer.drain(now: 5).count / 2 == 4000)   // up to one second ago
        mixer.append([Float](repeating: 0.25, count: 1000), to: .computer, at: 5)
        mixer.append([Float](repeating: 0.5, count: 1000), to: .microphone, at: 5)
        let (mic, computer) = sides(mixer.finish())
        #expect(mic.count == 2000)
        #expect(mic.allSatisfy { close($0, 0.5) })
        #expect(computer[..<1000].allSatisfy { close($0, 0) })
        #expect(computer[1000...].allSatisfy { close($0, 0.25) })
    }

    @Test mutating func audioForATimeAlreadyWrittenIsDropped() {
        mixer.append([Float](repeating: 0.5, count: 3000), to: .microphone, at: 0)
        _ = mixer.drain(now: 3)                                                    // written up to 2.0 s
        mixer.append([Float](repeating: 0.25, count: 2000), to: .computer, at: 0.5)   // reaches to 2.5 s
        let computer = sides(mixer.finish()).computer
        #expect(computer.count == 1000)
        #expect(computer[..<500].allSatisfy { close($0, 0.25) })
        #expect(computer[500...].allSatisfy { close($0, 0) })
    }

    @Test mutating func drainingInPiecesEqualsDrainingOnce() {
        var other = mixer
        var pieces: [Int16] = []
        for i in 0..<20 {
            let buffer = (0..<100).map { Float(i * 100 + $0) / 4000 }
            for side in ConversationMixer.Side.allCases {
                mixer.append(buffer, to: side, at: Double(i) * 0.1)
                other.append(buffer, to: side, at: Double(i) * 0.1)
            }
            pieces += mixer.drain(now: Double(i) * 0.1)
        }
        #expect(pieces + mixer.finish() == other.finish())
    }
}
