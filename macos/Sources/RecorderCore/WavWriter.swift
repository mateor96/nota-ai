import Foundation

/// Writes 16-bit stereo WAV so that a crash costs seconds, not the recording.
///
/// The header is brought up to date regularly while recording. A file whose
/// writer died is therefore a valid WAV; whatever was appended after the last
/// update is recovered by `repair`.
public final class WavWriter {
    static let headerSize = 44
    private static let channels = 2
    private static let bytesPerFrame = channels * 2

    private let handle: FileHandle
    private let rate: Int
    private var dataBytes = 0
    private var bytesAtLastHeader = 0
    public let url: URL

    public var duration: Double { Double(dataBytes / Self.bytesPerFrame) / Double(rate) }

    public init(url: URL, rate: Double = RecordingFormat.sampleRate) throws {
        self.url = url
        self.rate = Int(rate)
        // Owner-only: this is a private conversation.
        guard FileManager.default.createFile(
            atPath: url.path, contents: Self.header(dataBytes: 0, rate: Int(rate)),
            attributes: [.posixPermissions: 0o600])
        else { throw CocoaError(.fileWriteUnknown, userInfo: [NSFilePathErrorKey: url.path]) }
        handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
    }

    public func append(_ samples: [Int16]) throws {
        guard !samples.isEmpty else { return }
        let data = samples.withUnsafeBytes { Data($0) }   // arm64 and x86 are little-endian, as WAV is
        try handle.write(contentsOf: data)
        dataBytes += data.count
        if dataBytes - bytesAtLastHeader >= 5 * rate * Self.bytesPerFrame { try updateHeader() }
    }

    public func close() throws {
        try updateHeader()
        try handle.synchronize()
        try handle.close()
    }

    private func updateHeader() throws {
        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: Self.header(dataBytes: dataBytes, rate: rate))
        try handle.seekToEnd()
        bytesAtLastHeader = dataBytes
    }

    /// Make the header of an abandoned file match its length.
    public static func repair(_ url: URL, rate: Double = RecordingFormat.sampleRate) throws {
        let handle = try FileHandle(forUpdating: url)
        defer { try? handle.close() }
        let size = Int(try handle.seekToEnd())
        guard size >= headerSize else { throw CocoaError(.fileReadCorruptFile) }
        let whole = (size - headerSize) / bytesPerFrame * bytesPerFrame
        try handle.truncate(atOffset: UInt64(headerSize + whole))
        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: header(dataBytes: whole, rate: Int(rate)))
    }

    private static func header(dataBytes: Int, rate: Int) -> Data {
        var d = Data()
        func u32(_ v: Int) { withUnsafeBytes(of: UInt32(clamping: v).littleEndian) { d.append(contentsOf: $0) } }
        func u16(_ v: Int) { withUnsafeBytes(of: UInt16(v).littleEndian) { d.append(contentsOf: $0) } }
        d.append(contentsOf: "RIFF".utf8); u32(36 + dataBytes)
        d.append(contentsOf: "WAVEfmt ".utf8); u32(16); u16(1); u16(channels)
        u32(rate); u32(rate * bytesPerFrame); u16(bytesPerFrame); u16(16)
        d.append(contentsOf: "data".utf8); u32(dataBytes)
        return d
    }
}
