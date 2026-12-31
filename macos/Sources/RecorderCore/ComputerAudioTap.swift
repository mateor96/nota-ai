import CoreAudio
import Foundation

/// A process tap on everything this Mac plays, readable as an input device.
///
/// The tap sits before the output device, so what it hears does not depend on
/// speakers, headphones or volume, and playback is not affected. It covers
/// all processes rather than only the call app: call apps play through helper
/// processes that come and go, and a missed one would be a silent recording.
final class ComputerAudioTap {
    private var tap = AudioObjectID(kAudioObjectUnknown)
    private(set) var device = AudioObjectID(kAudioObjectUnknown)

    init() throws {
        let description = CATapDescription(monoGlobalTapButExcludeProcesses: [])
        description.name = "Nota Recorder"
        description.isPrivate = true
        description.muteBehavior = .unmuted
        try check(AudioHardwareCreateProcessTap(description, &tap), "Creating the computer audio tap")

        // No sub-device: tied to an output device, the aggregate would die
        // with it the moment a headset is unplugged.
        let aggregate: [String: Any] = [
            kAudioAggregateDeviceNameKey: "Nota Recorder",
            kAudioAggregateDeviceUIDKey: UUID().uuidString,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceTapAutoStartKey: false,
            kAudioAggregateDeviceTapListKey: [[
                kAudioSubTapUIDKey: description.uuid.uuidString,
                kAudioSubTapDriftCompensationKey: true,
            ]],
        ]
        do {
            try check(AudioHardwareCreateAggregateDevice(aggregate as CFDictionary, &device),
                      "Creating the computer audio device")
        } catch {
            destroy()
            throw error
        }
    }

    deinit { destroy() }

    func destroy() {
        if device != kAudioObjectUnknown { AudioHardwareDestroyAggregateDevice(device) }
        if tap != kAudioObjectUnknown { AudioHardwareDestroyProcessTap(tap) }
        device = AudioObjectID(kAudioObjectUnknown)
        tap = AudioObjectID(kAudioObjectUnknown)
    }
}
