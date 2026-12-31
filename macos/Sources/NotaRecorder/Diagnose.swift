import AVFoundation
import Foundation
import RecorderCore

#if DEBUG
/// `NotaRecorder --diagnose <seconds> <file.wav>`: record without the menu
/// bar and write what was heard on each side to `<file.wav>.json`.
///
/// Start it with `open -a "Nota Recorder" --args ...`. Started from a shell,
/// macOS would check the terminal's permissions instead of the app's.
///
/// Debug builds only: it records without anything on the screen saying so.
enum Diagnose {
    static func run(seconds: Double, output: URL) {
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            DispatchQueue.main.async { record(seconds, output, microphoneGranted: granted) }
        }
    }

    private static func record(_ seconds: Double, _ output: URL, microphoneGranted: Bool) {
        var peaks: [[String: Any]] = []
        func finish(_ report: [String: Any]) -> Never {
            let report = report.merging(["microphoneGranted": microphoneGranted, "status": peaks]) { a, _ in a }
            let data = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            try? data?.write(to: output.appendingPathExtension("json"))
            exit(0)
        }
        do {
            let recorder = try ConversationRecorder(url: output) { status in
                peaks.append([
                    "t": status.seconds, "microphone": status.microphoneName,
                    "microphonePeak": status.microphonePeak, "computerPeak": status.computerPeak,
                    "problem": status.problem ?? "", "restarts": status.restarts,
                ])
            }
            recorder.start { error in
                if let error { finish(["error": error.localizedDescription]) }
                DispatchQueue.main.asyncAfter(deadline: .now() + seconds) {
                    recorder.stop { result in
                        switch result {
                        case .success(let duration): finish(["duration": duration])
                        case .failure(let error):    finish(["error": error.localizedDescription])
                        }
                    }
                }
            }
        } catch {
            finish(["error": error.localizedDescription])
        }
    }
}
#endif
