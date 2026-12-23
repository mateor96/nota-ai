def estimate_tokens(text: str) -> int:
    """Roughly how many tokens a model reads `text` as; errs on the high side.

    Transcripts measured 3.0 to 3.3 characters per token (German and English,
    with the time stamps). Scripts outside the Latin blocks come out at up to
    a token per character.
    """
    wide = sum(ch > "\u024f" for ch in text)
    return int((len(text) - wide) / 2.8) + wide + 1
