"""
Offline checks for the model (#63, then Sonnet 5.5 in #99) and the cached
system prompt (#64).
Run:  python test_model_and_caching.py

No network: the Anthropic client is replaced by a stand-in that records the
keyword arguments each call site sends and hands back a canned message. What
is worth pinning here is not the wording but the *shape* of the request —
which thinking mode each call site asks for, and what sits on either side of
the cache breakpoint. Both are things a later edit can quietly undo without
any test failing anywhere else.
"""

from agent import (CHAT_EFFORT, FAST_BRIEF, FAST_EFFORT, MODEL, RECAP_FAST_BRIEF,
                   REFUSAL_REPLY, MykolaAgent, _model_label, _personalization, _personalized_system,
                   _stable_system, _system_blocks)


class _TextBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class _Message:
    model = "claude-sonnet-5-5"   # what the API reports it answered on

    def __init__(self, text="Good evening.", stop_reason="end_turn"):
        self.content = [_TextBlock(text)] if text else []
        self.stop_reason = stop_reason


class _Stream:
    """Enough of the SDK's streaming context manager for `answer()`."""

    def __init__(self, message):
        self._message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @property
    def text_stream(self):
        return (b.text for b in self._message.content if b.type == "text")

    def get_final_message(self):
        return self._message


class _Messages:
    def __init__(self, message):
        self._message = message
        self.calls = []

    def create(self, **kwargs):          # nothing, since kuantorflow#495
        self.calls.append(kwargs)
        return self._message

    def stream(self, **kwargs):          # answer() and recap()
        self.calls.append(kwargs)
        return _Stream(self._message)


class _Client:
    def __init__(self, message):
        self.messages = _Messages(message)


class _EmptyKB:
    """`answer()` retrieves before it asks; nothing needs to come back."""

    def retrieve(self, question, top_k=None):
        return []


def _agent(message):
    agent = MykolaAgent.__new__(MykolaAgent)
    agent.kb = _EmptyKB()
    agent.client = _Client(message)
    agent.card_saver = None
    agent.name_saver = None
    agent._cards_db = None
    return agent


def main() -> None:
    # --- the model -------------------------------------------------------
    # Sonnet 5.5 since #99, for cost: about 60% less per reply than Opus 5.
    assert MODEL == "claude-sonnet-5-5", MODEL

    # --- Mykola knows which Claude he is (#63) ---------------------------
    assert _model_label("claude-sonnet-5-5") == "Claude Sonnet 5.5"
    assert _model_label("claude-opus-5") == "Claude Opus 5"
    assert _model_label("claude-opus-4-8") == "Claude Opus 4.8"
    assert _model_label("claude-haiku-4-5-20251001") == "Claude Haiku 4.5", \
        "a dated snapshot id carries a stamp nobody says aloud"
    # The point of deriving the label: swapping MODEL must swap what he says,
    # so he can never name a model he is not running on.
    assert _model_label() in _stable_system(), \
        "the running model's name must reach the prompt"

    # --- the prompt splits without changing ------------------------------
    # The one-string form is what the CLI and the persona tests read, so the
    # blocks must join back into exactly it — otherwise the cached path and
    # the tested path are two different prompts.
    for name, hidden in [(None, None), ("Anton", None), (None, ["Russian"]),
                         ("Anna Maria", ["Ukrainian", "Russian"]),
                         ("   ", ["Klingon"])]:
        blocks = _system_blocks(name, hidden, cache=True)
        assert "\n\n".join(b["text"] for b in blocks) == \
            _personalized_system(name, hidden), (name, hidden)
        assert "cache_control" in blocks[0], "the stable block carries the mark"
        assert all("cache_control" not in b for b in blocks[1:]), \
            "a breakpoint after the personalization would cache nothing shared"

    assert "cache_control" not in _system_blocks("Anton")[0], \
        "caching is opt-in: a prompt sent once is a write with no read"

    # The precondition for caching at all: the prefix is the same text for
    # everybody. If a visitor's name ever leaks into it, every learner
    # invalidates every other learner's entry.
    assert _stable_system() == _stable_system(), "the prefix must be stable"
    assert "Anton" not in _stable_system()
    assert "Anton" in _personalization("Anton")
    assert _personalization() == "", "nothing to say means no second block"
    # Roughly: 512 tokens is Sonnet 5.5's minimum cacheable prefix and English
    # runs well under 4 characters per token, so this is a safe offline proxy
    # for "long enough to cache" without spending an API call to count.
    assert len(_stable_system()) > 4 * 512, "too short to cache"

    # --- what each call site asks for ------------------------------------
    agent = _agent(_Message("A short recap."))
    agent.recap("user: hello\nMykola: good evening", user_name="Anton")
    (recap_call,) = agent.client.messages.calls
    # Sonnet 5.5 thinks when the parameter is omitted; RECAP_MAX_TOKENS caps
    # thinking and text together, so a thinking recap can arrive truncated —
    # or empty, which the site silently drops. `disabled` is a 400 on Sonnet
    # 5.5 (#99); `between_tools` is its thinking-off, and takes nothing else
    # inside `thinking` and no effort above high (the default, sent as none).
    assert recap_call["thinking"] == {"type": "between_tools"}, recap_call["thinking"]
    assert "output_config" not in recap_call
    assert recap_call["model"] == MODEL
    assert isinstance(recap_call["system"], str), \
        "the recap is one-shot; there is no second request to read a cache"

    agent = _agent(_Message("Good evening, Anton."))
    out = agent.answer("hello", user_name="Anton", hidden_languages=["Russian"])
    (answer_call,) = agent.client.messages.calls
    assert answer_call["thinking"] == {"type": "adaptive"}
    assert answer_call["model"] == MODEL
    # Effort is recalibrated on Sonnet 5.5, so it is set, never inherited
    # (#99): the API's default (high) is not what Opus 5's high was.
    assert answer_call["output_config"] == {"effort": CHAT_EFFORT}
    assert CHAT_EFFORT == "medium" and FAST_EFFORT == "low", (CHAT_EFFORT, FAST_EFFORT)
    system = answer_call["system"]
    assert isinstance(system, list) and "cache_control" in system[0], \
        "the chat path re-sends this prompt every turn; it should be cached"
    assert "Anton" not in system[0]["text"], "personalization sits after it"
    assert "Anton" in system[1]["text"]
    assert out["response"] == "Good evening, Anton."

    # --- a refusal is an answer, not a blank ------------------------------
    # Sonnet 5.5's classifiers decline with HTTP 200, stop_reason "refusal" and no
    # text. Unhandled that reaches the learner as an empty message.
    agent = _agent(_Message("", stop_reason="refusal"))
    assert agent.answer("...")["response"] == REFUSAL_REPLY

    agent = _agent(_Message("", stop_reason="refusal"))
    assert agent.recap("user: hello") == "", \
        "a refused recap is no recap; there is no question to answer instead"

    # A refusal after some text has already streamed keeps what was said.
    agent = _agent(_Message("Half an answer", stop_reason="refusal"))
    assert agent.answer("...")["response"] == "Half an answer"

    # --- fast thinking (#50) ----------------------------------------------
    # Two levers under one switch, because the wait has two halves: `effort`
    # decides how long Claude deliberates before any text exists, and the note
    # decides how much he then writes. Measured at 3.17s/7.04s without and
    # 0.98s/1.98s with, and `effort` alone left the reply length untouched.
    agent = _agent(_Message("Brief."))
    agent.answer("hello", user_name="Anton", fast=True)
    (call,) = agent.client.messages.calls
    assert call["output_config"] == {"effort": FAST_EFFORT}
    system = call["system"]
    assert FAST_BRIEF in system[-1]["text"], "the brevity note is not sent"
    assert "cache_control" not in system[-1],         "the note must not be a cache breakpoint of its own"
    assert FAST_BRIEF not in system[0]["text"], (
        "the note sits *after* the cached prefix — inside it, one learner "
        "turning fast thinking on would give every other learner a different "
        "prompt to cache")

    # Off is the default, and it sends CHAT_EFFORT. Until #99 it sent nothing
    # and took the API's default, which was right on Opus 5; on Sonnet 5.5 the
    # levels are recalibrated, so the default is no longer a known quantity.
    agent = _agent(_Message("At length."))
    agent.answer("hello")
    (call,) = agent.client.messages.calls
    assert call["output_config"] == {"effort": CHAT_EFFORT}
    assert all(FAST_BRIEF not in b["text"] for b in call["system"])

    # --- the recap streams, and fast thinking reaches it (kuantorflow#495) ---
    # The site types the recap out as it arrives, like any answer, so it has
    # to arrive in pieces; `recap()` is the same request drained into a string.
    class _Chunked(_Message):
        def __init__(self, parts):
            super().__init__("")
            self.content = [_TextBlock(t) for t in parts]
    agent = _agent(_Chunked(["Last time ", "we worked on ", "'reluctant'."]))
    assert list(agent.stream_recap("user: hello")) ==         ["Last time ", "we worked on ", "'reluctant'."], "the deltas, in order"
    agent = _agent(_Chunked(["Last time ", "we worked on ", "'reluctant'."]))
    assert agent.recap("user: hello") == "Last time we worked on 'reluctant'."

    agent = _agent(_Message("Never sent."))
    assert list(agent.stream_recap("   ")) == [] and agent.recap("") == ""
    assert agent.client.messages.calls == [],         "nothing to recap must not reach the model -- it is paid for"

    # Fast thinking: the recap's own brevity note, in the prompt. Not the
    # chat's FAST_BRIEF (it is about answering a question), and no `effort`:
    # the recap has thinking disabled, so there is no deliberation to cut.
    agent = _agent(_Message("Brief."))
    agent.recap("user: hello", user_name="Anton", fast=True)
    (call,) = agent.client.messages.calls
    prompt = call["messages"][0]["content"]
    assert prompt.rstrip().endswith(RECAP_FAST_BRIEF),         "the note must come last, so it overrides the lengths above it"
    assert FAST_BRIEF not in prompt and FAST_BRIEF not in call["system"]
    assert "output_config" not in call
    assert call["thinking"] == {"type": "between_tools"}

    agent = _agent(_Message("At length."))
    agent.recap("user: hello")
    (call,) = agent.client.messages.calls
    assert RECAP_FAST_BRIEF not in call["messages"][0]["content"],         "off is the default, and it sends no note"

    # --- nothing sends what Sonnet 5.5 rejects (#99) ----------------------
    # Each of these is a 400 on Sonnet 5.5, and every call site is above.
    for call in agent.client.messages.calls + [recap_call, answer_call]:
        assert call["thinking"] != {"type": "disabled"}
        assert call.get("tool_choice", {"type": "none"})["type"] in ("none", "auto")

    print("test_model_and_caching.py: all checks passed")


if __name__ == "__main__":
    main()
