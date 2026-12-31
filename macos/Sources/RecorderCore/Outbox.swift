import Foundation

/// Recordings on their way to the archive, one set of files each:
///
///     <id>.json   what it is; written before the recording starts
///     <id>.wav    the recording, growing while the call lasts
///     <id>.m4a    the same, compressed; replaces the WAV
///
/// They are deleted only after the server has accepted the recording. What is
/// left after a crash, or while the server was away, is therefore picked up by
/// the same `deliver` that handles a normal ending.
public struct Outbox: Sendable {
    public struct Item: Codable, Equatable, Identifiable, Sendable {
        public let id: String
        public let title: String
        public let startedAt: Date
    }

    public enum Delivery: Equatable, Sendable {
        case accepted(jobID: String)
        /// There was no audio in it.
        case empty
    }

    public let folder: URL

    public init(folder: URL) throws {
        self.folder = folder
        try FileManager.default.createDirectory(
            at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
    }

    public static var defaultFolder: URL {
        FileManager.default.homeDirectoryForCurrentUser.appending(path: ".transcribe/recordings", directoryHint: .isDirectory)
    }

    public func begin(title: String, at date: Date = Date()) throws -> (item: Item, wav: URL) {
        let item = Item(id: UUID().uuidString.lowercased(), title: title, startedAt: date)
        try JSONEncoder().encode(item).write(to: file(item, "json"), options: .atomic)
        return (item, file(item, "wav"))
    }

    /// Everything not delivered yet, oldest first.
    public func pending() -> [Item] {
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension == "json" }
            .compactMap { try? JSONDecoder().decode(Item.self, from: Data(contentsOf: $0)) }
            .sorted { $0.startedAt < $1.startedAt }
    }

    public func discard(_ item: Item) {
        // The description goes last: without it the audio would be orphaned.
        for ext in ["upload", "m4a", "wav", "json"] { try? FileManager.default.removeItem(at: file(item, ext)) }
    }

    /// Bring a finished or abandoned recording to the server. Safe to repeat
    /// after any failure; the recording is kept until this succeeds.
    public func deliver(_ item: Item, to client: NotaClient) async throws -> Delivery {
        guard let audio = try prepare(item) else {
            discard(item)
            return .empty
        }
        let stamp = item.startedAt.formatted(Date.ISO8601FormatStyle(timeZone: .current)
            .year().month().day().dateTimeSeparator(.space).time(includingFractionalSeconds: false))
        let name = "\(item.title) \(stamp.dropLast(3).replacing(":", with: "-")).\(audio.pathExtension)"
        let jobID = try await client.upload(audio, named: name)
        discard(item)
        return .accepted(jobID: jobID)
    }

    /// The file to upload, or nil if nothing was recorded.
    private func prepare(_ item: Item) throws -> URL? {
        let wav = file(item, "wav"), m4a = file(item, "m4a")
        // While the WAV exists it is the original, and an M4A next to it may be half-written.
        guard FileManager.default.fileExists(atPath: wav.path) else {
            return FileManager.default.fileExists(atPath: m4a.path) ? m4a : nil
        }
        let size = try FileManager.default.attributesOfItem(atPath: wav.path)[.size] as? Int ?? 0
        guard size > WavWriter.headerSize else { return nil }
        try WavWriter.repair(wav)
        do {
            try AudioCompressor.compress(wav, to: m4a)
        } catch {
            return wav   // large, but it is the recording
        }
        try FileManager.default.removeItem(at: wav)
        return m4a
    }

    func file(_ item: Item, _ ext: String) -> URL { folder.appending(path: "\(item.id).\(ext)") }
}
