import AVFoundation
import Testing
@testable import RecorderCore

@Suite struct OutboxTests {
    let folder = FileManager.default.temporaryDirectory.appending(path: "nota-tests-\(UUID().uuidString)")
    let outbox: Outbox

    init() throws { outbox = try Outbox(folder: folder) }

    var files: [String] { ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).sorted() }

    /// One second of a tone on the left, as the recorder writes it.
    func record(seconds: Int = 1, finished: Bool = true) throws -> Outbox.Item {
        let (item, url) = try outbox.begin(title: "Zoom call", at: Date(timeIntervalSince1970: 1_800_000_000))
        let writer = try WavWriter(url: url)
        for _ in 0..<seconds {
            try writer.append((0..<48_000).map { $0.isMultiple(of: 2) ? Int16(8000 * sin(Double($0 / 2) * 0.1)) : 0 })
        }
        if finished { try writer.close() }
        return item
    }

    @Test func deliversCompressedAndCleansUp() async throws {
        let item = try record(seconds: 3)
        nonisolated(unsafe) var seen: (URLRequest, Data)?
        let result = try await outbox.deliver(item, to: StubServer.client { seen = ($0, $1); return try accepts($0, $1) })
        #expect(result == .accepted(jobID: "job-1"))
        #expect(files == [])
        let (request, body) = try #require(seen)
        #expect(request.url?.path() == "/transcribe")
        #expect(request.url?.query() == "source=call")
        #expect(request.value(forHTTPHeaderField: "Origin") == nil)
        let head = String(decoding: body.prefix(400), as: UTF8.self)
        #expect(head.contains(#"name="file"; filename="Zoom call 20"#))
        #expect(head.contains(".m4a\""))
        #expect(body.count < 100_000)   // 288 kB as WAV
    }

    @Test func keepsTheRecordingWhileTheServerIsAway() async throws {
        let item = try record()
        await #expect(throws: NotaClient.Failure.unreachable) {
            try await outbox.deliver(item, to: StubServer.client { _, _ in throw URLError(.cannotConnectToHost) })
        }
        #expect(files == ["\(item.id).json", "\(item.id).m4a"])
        #expect(outbox.pending() == [item])
        #expect(try await outbox.deliver(item, to: StubServer.client(accepts)) == .accepted(jobID: "job-1"))
        #expect(files == [])
    }

    @Test func keepsTheRecordingWhenRefused() async throws {
        let item = try record()
        await #expect(throws: NotaClient.Failure.refused("file too large")) {
            try await outbox.deliver(item, to: StubServer.client { _, _ in (413, #"{"error":"file too large"}"#) })
        }
        #expect(outbox.pending() == [item])
    }

    @Test func recoversARecordingCutOffByACrash() async throws {
        // Seven seconds, header last updated at five, three stray bytes at the end.
        let item = try record(seconds: 7, finished: false)
        let wav = outbox.file(item, "wav")
        let handle = try FileHandle(forWritingTo: wav)
        try handle.seekToEnd(); try handle.write(contentsOf: Data([1, 2, 3])); try handle.close()
        // A compression that was interrupted as well.
        try Data("half".utf8).write(to: outbox.file(item, "m4a"))

        await #expect(throws: NotaClient.Failure.unreachable) {
            try await outbox.deliver(item, to: StubServer.client { _, _ in throw URLError(.timedOut) })
        }
        let audio = try AVAudioFile(forReading: outbox.file(item, "m4a"))
        #expect(abs(Double(audio.length) / audio.fileFormat.sampleRate - 7) < 0.1)
        #expect(!FileManager.default.fileExists(atPath: wav.path))
    }

    @Test func aRecordingWithoutAudioIsDropped() async throws {
        let empty = try record(seconds: 0)
        let (never, _) = try outbox.begin(title: "Never started")
        for item in [empty, never] {
            #expect(try await outbox.deliver(item, to: StubServer.client(accepts)) == .empty)
        }
        #expect(files == [])
    }

    @Test func uploadBodyIsTheFileUnchanged() throws {
        let source = folder.appending(path: "in.bin"), body = folder.appending(path: "body")
        let bytes = Data((0..<3_000_000).map { UInt8(truncatingIfNeeded: $0 &* 31) })
        try bytes.write(to: source)
        try NotaClient.writeBody(of: source, named: "a\"b\r\nX: y.m4a", boundary: "B", to: body)
        let written = try Data(contentsOf: body)
        let headEnd = try #require(written.range(of: Data("\r\n\r\n".utf8))).upperBound
        let head = String(decoding: written[..<headEnd], as: UTF8.self)
        #expect(head == "--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a_b_X: y.m4a\"\r\nContent-Type: application/octet-stream\r\n\r\n")
        let end = Data("\r\n--B--\r\n".utf8)
        #expect(written[headEnd...].dropLast(end.count) == bytes)
        #expect(written.suffix(end.count) == end)
    }

    @Test func recordingsAreReadableByTheOwnerOnly() throws {
        let item = try record()
        let mode = try FileManager.default.attributesOfItem(atPath: outbox.file(item, "wav").path)[.posixPermissions] as? Int
        #expect(mode == 0o600)
    }
}
