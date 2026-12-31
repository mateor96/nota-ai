import Foundation
import RecorderCore

/// Starts the Nota.ai server when a recording needs it and it is not running.
@MainActor
final class ServerLauncher {
    private let client: NotaClient
    private var process: Process?

    init(client: NotaClient) { self.client = client }

    /// True once the server answers. Waits while it starts: loading its
    /// libraries takes a while after a reboot.
    func ensureRunning() async -> Bool {
        if await client.isRunning() { return true }
        guard launch() else { return false }
        for _ in 0..<90 {
            try? await Task.sleep(for: .seconds(1))
            if await client.isRunning() { return true }
            if process?.isRunning != true { return false }
        }
        return false
    }

    /// Where the server is and how to find `uv` and `ffmpeg` was written into
    /// Info.plist by build-app.sh; an app started from the Dock has no shell PATH.
    private func launch() -> Bool {
        if process?.isRunning == true { return true }
        let info = Bundle.main.infoDictionary ?? [:]
        guard let directory = info["NotaServerDirectory"] as? String, let path = info["NotaServerPath"] as? String,
              let host = client.baseURL.host(), let port = client.baseURL.port else { return false }
        let log = FileManager.default.homeDirectoryForCurrentUser.appending(path: ".transcribe/server.log")
        FileManager.default.createFile(atPath: log.path, contents: nil, attributes: [.posixPermissions: 0o600])

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["uv", "run", "uvicorn", "app.main:app", "--host", host, "--port", String(port)]
        process.currentDirectoryURL = URL(fileURLWithPath: directory)
        process.environment = ProcessInfo.processInfo.environment.merging(["PATH": path]) { $1 }
        if let output = try? FileHandle(forWritingTo: log) {
            process.standardOutput = output
            process.standardError = output
        }
        // Not stopped when this app quits: it may be in the middle of a transcription.
        guard (try? process.run()) != nil else { return false }
        self.process = process
        return true
    }
}
