import CoreAudio
import Foundation

public enum Microphones {
    /// The microphone the call app is using, if it is using one.
    static func inUse(by processes: [AudioObjectID]) -> AudioObjectID? {
        processes
            .filter { $0.flag(kAudioProcessPropertyIsRunningInput) }
            .flatMap { $0.objects(kAudioProcessPropertyDevices, scope: kAudioObjectPropertyScopeInput) }
            .first(where: isPhysicalInput)
    }

    static var defaultInput: AudioObjectID? {
        AudioObjectID.system.value(kAudioHardwarePropertyDefaultInputDevice, AudioObjectID(0)).flatMap { $0 == 0 ? nil : $0 }
    }

    /// Call apps often wrap the microphone in an aggregate device of their
    /// own, for echo cancellation. That one is private to them.
    private static func isPhysicalInput(_ device: AudioObjectID) -> Bool {
        let transport = device.value(kAudioDevicePropertyTransportType, UInt32(0))
        return transport != nil && transport != kAudioDeviceTransportTypeAggregate
            && transport != kAudioDeviceTransportTypeVirtual
            && !device.objects(kAudioDevicePropertyStreams, scope: kAudioObjectPropertyScopeInput).isEmpty
    }

    static func name(of device: AudioObjectID) -> String {
        device.string(kAudioObjectPropertyName) ?? "Microphone"
    }
}
