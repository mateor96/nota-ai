import AppKit
import RecorderCore
import SwiftUI

/// A small floating panel rather than a system notification: macOS holds
/// notifications back while the screen is shared or a Focus is on, which is
/// exactly when calls happen. It never takes the keyboard focus.
@MainActor
final class PromptPanel: PromptPresenter {
    private var panel: NSPanel?
    private var expiry: Task<Void, Never>?
    private var content = PromptContent()

    func show(_ prompt: Prompt, answered: @escaping @MainActor (PromptAnswer) -> Void) {
        close()
        let content = PromptContent()
        content.title = prompt.title
        self.content = content
        let answer: @MainActor (PromptAnswer) -> Void = { [weak self, weak content] answer in
            // Only while this prompt is the one showing.
            guard let self, let content, self.content === content, self.panel != nil else { return }
            self.close()
            answered(answer)
        }
        let view = FirstClickView(rootView: PromptView(prompt: prompt, content: content, answer: answer))
        view.frame.size = view.fittingSize

        let panel = NSPanel(contentRect: view.frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.contentView = view
        panel.isFloatingPanel = true
        panel.level = .statusBar
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.hasShadow = true
        panel.hidesOnDeactivate = false
        panel.isReleasedWhenClosed = false
        panel.sharingType = .none   // not for the others in a shared screen
        if let area = (NSScreen.main ?? NSScreen.screens.first)?.visibleFrame {
            panel.setFrameOrigin(NSPoint(x: area.maxX - view.frame.width - 12, y: area.maxY - view.frame.height - 12))
        }
        panel.orderFrontRegardless()
        self.panel = panel

        if let seconds = prompt.expiresAfter {
            expiry = Task {
                try? await Task.sleep(for: .seconds(seconds))
                if !Task.isCancelled { answer(.dismissed) }
            }
        }
    }

    func update(title: String) { content.title = title }

    func close() {
        expiry?.cancel()
        expiry = nil
        panel?.close()
        panel = nil
    }
}

/// The panel is never the active window. A click must work all the same
/// instead of merely activating it.
private final class FirstClickView<Content: View>: NSHostingView<Content> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

/// The system's prominent style is grey in a window that is not active.
private struct PrimaryButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .padding(.horizontal, 12).padding(.vertical, 4)
            .foregroundStyle(.white)
            .background(Color.accentColor.opacity(configuration.isPressed ? 0.7 : 1), in: RoundedRectangle(cornerRadius: 6))
    }
}

/// The part of a prompt that can change while it is showing.
@Observable
private final class PromptContent {
    var title = ""
}

private struct PromptView: View {
    let prompt: Prompt
    let content: PromptContent
    let answer: @MainActor (PromptAnswer) -> Void
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: prompt.symbol).font(.title2).foregroundStyle(.tint).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text(content.title).font(.headline).monospacedDigit()
                    Text(prompt.text).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 0)
                Button { answer(.dismissed) } label: { Image(systemName: "xmark") }
                    .buttonStyle(.plain).foregroundStyle(.secondary).accessibilityLabel("Dismiss")
            }
            HStack {
                if prompt.offersConsentNotice {
                    Button(copied ? "Copied" : "Copy consent request") {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(ConsentNotice.text, forType: .string)
                        copied = true
                    }.buttonStyle(.link)
                }
                Spacer()
                if let secondary = prompt.secondary { Button(secondary.title) { answer(.secondary) } }
                Button(prompt.primary.title) { answer(.primary) }.buttonStyle(PrimaryButtonStyle())
            }
        }
        .padding(14)
        .frame(width: 380)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
    }
}

enum ConsentNotice {
    static var text: String {
        Locale.preferredLanguages.first?.hasPrefix("de") == true
            ? "Ich würde unser Gespräch gerne aufnehmen und lokal auf meinem Rechner transkribieren. Ist das für alle in Ordnung?"
            : "I would like to record our conversation and transcribe it locally on my computer. Is that okay with everyone?"
    }
}
