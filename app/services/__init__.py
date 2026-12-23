# Output-token caps. A cap only has to be high enough: a model that is done
# stops by itself, and the unused rest costs nothing.
#
# Cloud: several current models cannot be told not to think (see the provider
# modules), and what they think counts against the cap. OpenAI recommends
# leaving at least 25,000 tokens for reasoning and answer together.
MAX_OUTPUT_TOKENS = 32_000
# Local servers run with thinking off, so this is for the answer alone. The
# longest one measured was under 1,900 tokens (a full set of notes on an hour
# of talk). Not higher, because a small model that starts repeating itself
# only stops here, and at local speeds every 1,000 tokens take half a minute.
LOCAL_MAX_OUTPUT_TOKENS = 8_192

# Said when a model's whole answer was thinking. Thinking is switched off
# wherever the API allows it, so this is about models that ignore that.
ONLY_THINKING = (
    "The model used its entire output budget thinking and never wrote the "
    "summary. This happens with reasoning (\"thinking\") models that cannot be "
    "told to skip it — switch to a different model in settings."
)
