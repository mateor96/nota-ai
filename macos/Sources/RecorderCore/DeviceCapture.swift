import AVFoundation
import CoreAudio

/// Reads the input of one Core Audio device as mono samples at the recording's rate.
///
/// Used for both sides of a call: a microphone is a device, and a process tap
/// is read through an aggregate device. Create and stop it on `control`; audio
/// arrives on `samples` (see ConversationRecorder for why these differ).
final class DeviceCapture {
    typealias Handler = (_ samples: [Float], _ hostSeconds: Double) -> Void

    let device: AudioObjectID
    private let control: DispatchQueue
    private let handler: Handler
    private let onInvalidated: () -> Void
    private let converter: AVAudioConverter
    private let monoFormat: AVAudioFormat
    private let outputFormat: AVAudioFormat
    private var ioProc: AudioDeviceIOProcID?
    private var listener: AudioObjectPropertyListenerBlock?
    private var stopped = false

    /// `onInvalidated` is called on `control` when the device disappears or changes its
    /// format (AirPods do when their microphone opens); the capture is of no
    /// use after that and has to be replaced.
    init(
        device: AudioObjectID, samples: DispatchQueue, control: DispatchQueue,
        handler: @escaping Handler, onInvalidated: @escaping () -> Void
    ) throws {
        guard let format = device.value(
            kAudioDevicePropertyStreamFormat, AudioStreamBasicDescription(), scope: kAudioObjectPropertyScopeInput),
            format.mSampleRate > 0,
            format.mFormatFlags & kAudioFormatFlagIsFloat != 0, format.mBitsPerChannel == 32,
            let mono = AVAudioFormat(standardFormatWithSampleRate: format.mSampleRate, channels: 1),
            let output = AVAudioFormat(standardFormatWithSampleRate: RecordingFormat.sampleRate, channels: 1),
            let converter = AVAudioConverter(from: mono, to: output)
        else { throw CoreAudioError(operation: "Reading the audio device's format", status: kAudioHardwareUnsupportedOperationError) }
        self.device = device
        self.control = control
        self.handler = handler
        self.onInvalidated = onInvalidated
        self.converter = converter
        monoFormat = mono
        outputFormat = output

        try check(AudioDeviceCreateIOProcIDWithBlock(&ioProc, device, samples) { [weak self] _, input, time, _, _ in
            self?.receive(input, time.pointee)
        }, "Preparing the audio device")
        do {
            try check(AudioDeviceStart(device, ioProc), "Starting the audio device")
        } catch {
            stop()
            throw error
        }
        watch()
    }

    deinit { stop() }

    func stop() {
        guard !stopped else { return }
        stopped = true
        if let listener {
            for selector in Self.watched {
                var address = AudioObjectID.address(selector)
                AudioObjectRemovePropertyListenerBlock(device, &address, control, listener)
            }
        }
        if let ioProc {
            AudioDeviceStop(device, ioProc)
            AudioDeviceDestroyIOProcID(device, ioProc)
        }
        ioProc = nil
    }

    private static let watched = [kAudioDevicePropertyNominalSampleRate, kAudioDevicePropertyDeviceIsAlive]

    private func watch() {
        let rate = monoFormat.sampleRate
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let self, !self.stopped else { return }
            let alive = self.device.flag(kAudioDevicePropertyDeviceIsAlive)
            let now = self.device.value(kAudioDevicePropertyNominalSampleRate, Float64(0)) ?? 0
            if !alive || now != rate { self.onInvalidated() }
        }
        for selector in Self.watched {
            var address = AudioObjectID.address(selector)
            AudioObjectAddPropertyListenerBlock(device, &address, control, block)
        }
        listener = block
    }

    private func receive(_ input: UnsafePointer<AudioBufferList>, _ time: AudioTimeStamp) {
        let buffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: input))
        guard let mono = downmix(buffers), let samples = resample(mono) else { return }
        let hostTime = time.mFlags.contains(.hostTimeValid) ? time.mHostTime : mach_absolute_time()
        if !samples.isEmpty { handler(samples, AVAudioTime.seconds(forHostTime: hostTime)) }
    }

    /// The average of all channels, whichever way the device groups them.
    private func downmix(_ buffers: UnsafeMutableAudioBufferListPointer) -> AVAudioPCMBuffer? {
        let bytes = MemoryLayout<Float>.size
        let live = buffers.filter { $0.mData != nil && $0.mNumberChannels > 0 && $0.mDataByteSize > 0 }
        guard let frames = live.map({ Int($0.mDataByteSize) / bytes / Int($0.mNumberChannels) }).min(), frames > 0,
              let out = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: AVAudioFrameCount(frames)),
              let target = out.floatChannelData?[0]
        else { return nil }
        out.frameLength = AVAudioFrameCount(frames)
        for i in 0..<frames { target[i] = 0 }
        let gain = 1 / Float(live.reduce(0) { $0 + Int($1.mNumberChannels) })
        for buffer in live {
            let channels = Int(buffer.mNumberChannels)
            let source = buffer.mData!.assumingMemoryBound(to: Float.self)
            for i in 0..<frames {
                for c in 0..<channels { target[i] += source[i * channels + c] * gain }
            }
        }
        return out
    }

    private func resample(_ mono: AVAudioPCMBuffer) -> [Float]? {
        let ratio = outputFormat.sampleRate / monoFormat.sampleRate
        let capacity = AVAudioFrameCount(Double(mono.frameLength) * ratio) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity) else { return nil }
        var fed = false
        var error: NSError?
        let status = converter.convert(to: out, error: &error) { _, state in
            // One buffer per call; "no data now" keeps the converter's state
            // for the next one, where "end of stream" would reset it.
            state.pointee = fed ? .noDataNow : .haveData
            defer { fed = true }
            return fed ? nil : mono
        }
        guard status != .error, let samples = out.floatChannelData?[0] else { return nil }
        return Array(UnsafeBufferPointer(start: samples, count: Int(out.frameLength)))
    }
}
