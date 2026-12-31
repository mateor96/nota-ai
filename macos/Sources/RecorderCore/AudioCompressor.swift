import AVFoundation

public enum AudioCompressor {
    /// Compress a recording to AAC, about a tenth of its size. The result is
    /// complete or the call throws; the original is not touched.
    public static func compress(_ source: URL, to destination: URL) throws {
        try? FileManager.default.removeItem(at: destination)
        let input = try AVAudioFile(forReading: source)
        let format = input.processingFormat
        do {
            // The file is finalised when `output` goes out of scope.
            let output = try AVAudioFile(forWriting: destination, settings: [
                AVFormatIDKey: kAudioFormatMPEG4AAC,
                AVSampleRateKey: format.sampleRate,
                AVNumberOfChannelsKey: format.channelCount,
                AVEncoderBitRateKey: 80_000,
            ])
            guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 65_536) else {
                throw CocoaError(.fileWriteUnknown)
            }
            while input.framePosition < input.length {
                try input.read(into: buffer)
                if buffer.frameLength == 0 { break }
                try output.write(from: buffer)
            }
        }
        // The original is deleted on the strength of this file. Make sure of it.
        let written = try AVAudioFile(forReading: destination)
        let missing = Double(input.length) / format.sampleRate
            - Double(written.length) / written.processingFormat.sampleRate
        guard abs(missing) < 0.25 else {
            try? FileManager.default.removeItem(at: destination)
            throw CocoaError(.fileWriteUnknown)
        }
        let handle = try FileHandle(forUpdating: destination)
        try handle.synchronize()
        try handle.close()
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: destination.path)
    }
}
