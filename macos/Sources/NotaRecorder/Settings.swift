import Foundation
import RecorderCore
import ServiceManagement

/// What the user has chosen in the menu.
enum Settings {
    private static var store: UserDefaults { .standard }

    /// Debug builds can be pointed at another server and folder at launch:
    /// `--args -serverURL http://127.0.0.1:8799 -recordingsFolder /tmp/x`.
    /// Not in the installed app, where it could divert private recordings.
    #if DEBUG
    static var serverURL: URL? { store.string(forKey: "serverURL").flatMap(URL.init(string:)) }
    static var recordingsFolder: URL {
        store.string(forKey: "recordingsFolder").map { URL(fileURLWithPath: $0, isDirectory: true) } ?? Outbox.defaultFolder
    }
    #else
    static let serverURL: URL? = nil
    static let recordingsFolder = Outbox.defaultFolder
    #endif

    /// Offer to record when a call starts.
    static var detectsCalls: Bool {
        get { store.object(forKey: "detectsCalls") as? Bool ?? true }
        set { store.set(newValue, forKey: "detectsCalls") }
    }

    /// Apps whose calls are recorded without asking. Empty unless the user adds one.
    static func recordsAutomatically(_ app: CallApp) -> Bool {
        (store.stringArray(forKey: "automaticApps") ?? []).contains(app.id)
    }
    static func setRecordsAutomatically(_ on: Bool, _ app: CallApp) {
        var ids = Set(store.stringArray(forKey: "automaticApps") ?? [])
        if on { ids.insert(app.id) } else { ids.remove(app.id) }
        store.set(ids.sorted(), forKey: "automaticApps")
    }

    static var startsAtLogin: Bool { SMAppService.mainApp.status == .enabled }
    static func setStartsAtLogin(_ on: Bool) throws {
        if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
    }
}
