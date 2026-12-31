import AppKit

let app = NSApplication.shared
app.setActivationPolicy(.accessory)

#if DEBUG
let arguments = CommandLine.arguments
if let i = arguments.firstIndex(of: "--diagnose"), arguments.count > i + 2, let seconds = Double(arguments[i + 1]) {
    Diagnose.run(seconds: seconds, output: URL(fileURLWithPath: arguments[i + 2]))
    app.run()
}
#endif

// A second copy would record every call twice.
if NSRunningApplication.runningApplications(withBundleIdentifier: Bundle.main.bundleIdentifier ?? "").count > 1 { exit(0) }

let delegate = MainActor.assumeIsolated { AppDelegate() }   // NSApplication does not retain it
app.delegate = delegate
app.run()
