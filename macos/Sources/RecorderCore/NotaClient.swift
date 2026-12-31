import Foundation

/// The Nota.ai server on this Mac.
public struct NotaClient: Sendable {
    public enum Failure: LocalizedError, Equatable {
        /// Nothing is listening, or not yet: worth another try later.
        case unreachable
        /// The server answered and said no.
        case refused(String)

        public var errorDescription: String? {
            switch self {
            case .unreachable:         return "Nota.ai is not running."
            case .refused(let reason): return "Nota.ai did not accept the recording: \(reason)"
            }
        }
    }

    public struct Job: Decodable, Equatable, Sendable {
        public let id: String
        public let status: String
        public let error: String?
    }

    public let baseURL: URL
    private let session: URLSession

    public init(baseURL: URL = URL(string: "http://127.0.0.1:8765")!, session: URLSession? = nil) {
        self.baseURL = baseURL
        let configuration = URLSessionConfiguration.ephemeral
        configuration.connectionProxyDictionary = [:]   // never send a private recording through a proxy
        configuration.timeoutIntervalForRequest = 60
        self.session = session ?? URLSession(configuration: configuration)
    }

    public func jobs() async throws -> [Job] {
        struct Answer: Decodable { let jobs: [Job] }
        return try JSONDecoder().decode(Answer.self, from: try await send(URLRequest(url: baseURL.appending(path: "jobs"))))
            .jobs
    }

    public enum Progress: Equatable, Sendable {
        case running, done, unreachable
        case failed(String)
        /// The server was restarted and did not finish the job.
        case interrupted
    }

    public func progress(of id: String) async -> Progress {
        do {
            if let job = try await jobs().first(where: { $0.id == id }) {
                switch job.status {
                case "done":  return .done
                case "error": return .failed(job.error ?? "Unknown error")
                default:      return .running
                }
            }
            // Finished jobs are listed for a while only; the archive knows.
            _ = try await send(URLRequest(url: baseURL.appending(path: "archive").appending(path: id)))
            return .done
        } catch Failure.refused {
            return .interrupted
        } catch {
            return .unreachable
        }
    }

    public func isRunning() async -> Bool { (try? await jobs()) != nil }

    public func transcriptURL(_ id: String) -> URL {
        URL(string: "\(baseURL.absoluteString)/#entry=\(id)")!
    }

    /// Hand a call recording over for transcription; returns the job id. Once
    /// this returns, the server has the file safely on disk.
    public func upload(_ file: URL, named filename: String) async throws -> String {
        // The multipart body goes through a file, so a long call is not held in memory.
        let boundary = "nota-\(UUID().uuidString)"
        let body = file.deletingPathExtension().appendingPathExtension("upload")
        defer { try? FileManager.default.removeItem(at: body) }
        try Self.writeBody(of: file, named: filename, boundary: boundary, to: body)

        var request = URLRequest(url: baseURL.appending(path: "transcribe").appending(queryItems: [
            URLQueryItem(name: "source", value: "call"),
        ]))
        request.httpMethod = "POST"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        struct Answer: Decodable { let job_id: String }
        return try JSONDecoder().decode(Answer.self, from: try await send(request, body: body)).job_id
    }

    private func send(_ request: URLRequest, body: URL? = nil) async throws -> Data {
        let data: Data, response: URLResponse
        do {
            if let body { (data, response) = try await session.upload(for: request, fromFile: body) }
            else { (data, response) = try await session.data(for: request) }
        } catch is URLError {
            throw Failure.unreachable
        }
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard code == 200 else {
            struct Refusal: Decodable { let error: String }
            throw Failure.refused((try? JSONDecoder().decode(Refusal.self, from: data))?.error ?? "HTTP \(code)")
        }
        return data
    }

    static func writeBody(of file: URL, named filename: String, boundary: String, to body: URL) throws {
        // These would end the header value early.
        let safeName = String(filename.map { "\"\\\r\n".contains($0) || $0.isNewline ? "_" : $0 })
        guard FileManager.default.createFile(atPath: body.path, contents: nil, attributes: [.posixPermissions: 0o600]) else {
            throw CocoaError(.fileWriteUnknown)
        }
        let output = try FileHandle(forWritingTo: body)
        defer { try? output.close() }
        let input = try FileHandle(forReadingFrom: file)
        defer { try? input.close() }
        try output.write(contentsOf: Data("""
            --\(boundary)\r
            Content-Disposition: form-data; name="file"; filename="\(safeName)"\r
            Content-Type: application/octet-stream\r
            \r

            """.utf8))
        while let chunk = try input.read(upToCount: 1 << 20), !chunk.isEmpty { try output.write(contentsOf: chunk) }
        try output.write(contentsOf: Data("\r\n--\(boundary)--\r\n".utf8))
    }
}
