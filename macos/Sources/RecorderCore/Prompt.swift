import Foundation

/// One message with up to two actions.
public struct Prompt {
    public struct Action {
        public let title: String
        let run: @MainActor () -> Void
    }
    /// A question must not be pushed aside by news; news can wait for its answer.
    public enum Kind { case question, news }

    public var kind = Kind.news
    public var symbol = "exclamationmark.triangle"
    public var title: String
    public var text: String
    public var primary = Action(title: "OK") {}
    public var secondary: Action?
    /// Closed without choosing an action.
    var dismissed: @MainActor () -> Void = {}
    public var expiresAfter: Double?
    /// Offer the text that asks the other participants for their consent.
    public var offersConsentNotice = false
}

public enum PromptAnswer: Sendable { case primary, secondary, dismissed }

/// Shows one prompt at a time. `answered` is called once, after the prompt is
/// gone, unless it was taken away with `close`.
@MainActor
public protocol PromptPresenter: AnyObject {
    func show(_ prompt: Prompt, answered: @escaping @MainActor (PromptAnswer) -> Void)
    /// Change the text of the prompt that is showing, without moving it.
    func update(title: String)
    func close()
}
