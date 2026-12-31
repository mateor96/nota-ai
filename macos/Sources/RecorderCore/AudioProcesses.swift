import CoreAudio
import Foundation

/// What one process is doing with audio right now.
public struct AudioProcess: Equatable, Sendable {
    public var object: AudioObjectID
    public var bundleID: String
    public var usesMicrophone: Bool
    public var playsAudio: Bool

    public init(object: AudioObjectID = 0, bundleID: String, usesMicrophone: Bool, playsAudio: Bool) {
        self.object = object
        self.bundleID = bundleID
        self.usesMicrophone = usesMicrophone
        self.playsAudio = playsAudio
    }

    /// The processes with a running audio stream. This reads Core Audio's
    /// bookkeeping only; no audio is captured and no permission is needed.
    public static func active() -> [AudioProcess] {
        AudioObjectID.system.objects(kAudioHardwarePropertyProcessObjectList).compactMap { object in
            let input = object.flag(kAudioProcessPropertyIsRunningInput)
            let output = object.flag(kAudioProcessPropertyIsRunningOutput)
            guard input || output, let bundleID = object.string(kAudioProcessPropertyBundleID) else { return nil }
            return AudioProcess(object: object, bundleID: bundleID, usesMicrophone: input, playsAudio: output)
        }
    }
}
