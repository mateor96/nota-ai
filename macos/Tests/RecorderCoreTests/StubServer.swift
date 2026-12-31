import Foundation
@testable import RecorderCore

/// Answers the client's requests in place of the server.
final class StubServer: URLProtocol {
    typealias Answer = (URLRequest, Data) throws -> (Int, String)
    nonisolated(unsafe) static var answers: [String: Answer] = [:]   // by host, so that tests can run in parallel

    static func client(_ answer: @escaping Answer) -> NotaClient {
        let host = "\(UUID().uuidString.lowercased()).test"
        lock.withLock { answers[host] = answer }
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubServer.self]
        return NotaClient(baseURL: URL(string: "http://\(host)")!, session: URLSession(configuration: configuration))
    }
    private static let lock = NSLock()

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}
    override func startLoading() {
        var body = Data()
        if let stream = request.httpBodyStream {
            stream.open()
            var chunk = [UInt8](repeating: 0, count: 65536)
            while case let n = stream.read(&chunk, maxLength: chunk.count), n > 0 { body.append(contentsOf: chunk[..<n]) }
        }
        let answer = Self.lock.withLock { Self.answers[request.url!.host()!]! }
        do {
            let (code, text) = try answer(request, body)
            client?.urlProtocol(self, didReceive: HTTPURLResponse(url: request.url!, statusCode: code, httpVersion: nil, headerFields: nil)!, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(text.utf8))
            client?.urlProtocolDidFinishLoading(self)
        } catch { client?.urlProtocol(self, didFailWithError: error) }
    }
}

let accepts: StubServer.Answer = { _, _ in (200, #"{"job_id":"job-1"}"#) }
