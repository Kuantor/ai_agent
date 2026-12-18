# CLAUDE.md — ai_agent (Mykola)

Guidance for Claude Code (and contributors) working in this repo.

## What this is

**Mykola** — a RAG (retrieval-augmented) study assistant for English learning:
TF-IDF retrieval over a Markdown knowledge base, answered by Claude. He is a
persona-rich "distinguished gentleman" named after the composer Mykola
Leontovych. This repo is used two ways:

1. **Imported by [KuantorFlow](https://github.com/Kuantor/kuantorflow)** as its
   chat widget — the agent code is imported, **never duplicated**.
2. As its own **standalone Flask app** (`flask_app.py`).

## Core modules

- **`agent.py`** — the importable `MykolaAgent` class (retrieval + Claude call
  + the `TOOLS` list: `add_flashcard`, `set_preferred_name`), the
  `api_error_response` helper, `SYSTEM_PROMPT` (the persona/voice), and a CLI
  (`python agent.py`).
- **`rag.py`** — `KnowledgeBase` (TF-IDF over `knowledge/*.md`, heading-split).
- **`knowledge/*.md`** — documents that *back* the persona (British English,
  French connections, music), so its signature moves are retrieved and cited,
  not improvised.
- **`flask_app.py`** — the standalone web chat.
- **`cards_db.py`** — `FlashcardsDB`, the **standalone** card store (MySQL,
  sqlite or a JSON demo). Embedded KuantorFlow never uses it: it injects
  `card_saver`, `topic_reader` and `card_reader` instead. Pointed at
  KuantorFlow's database, a card's topic is `topics.name` through
  `flashcards.topic_id` (#67), then a plain `category`/`topic`/`tag` column,
  then "general" — **never `pos`**. A standalone save resolves a topic name to
  an existing shared topic and never creates a topics row.

## The importable contract (keep it stable)

KuantorFlow calls `MykolaAgent`:

- `answer(question, history, on_text=None, user_name=None, hidden_languages=None)`
  → `{response, sources, history, saved_cards}`
- `recap(past_conversations, user_name=None, hidden_languages=None, away_hours=None)`
  — with `away_hours` (#54) the site has just restarted a stale conversation,
  so the recap opens by acknowledging the break; `build_recap_prompt()` and
  `describe_gap()` are module level so the wording is checkable offline.
  `fast` (#50) appends `RECAP_FAST_BRIEF`, the recap's own brevity note — not
  the chat's `FAST_BRIEF`, and no `effort`, since a recap has thinking off.
- `stream_recap(...)` — the same arguments, **yielding the text as it arrives**
  (kuantorflow#495: the site types the recap out like any answer). `recap()`
  is a drain of it, the `answer()`/`stream_answer()` shape, so the two cannot
  drift; nothing to recap yields nothing and makes no call.
- `__init__(card_saver=…, name_saver=…)` — KuantorFlow **injects the callables
  that touch its database**: `save_flashcard` so Mykola saves through the
  site's one write path (standalone falls back to `FlashcardsDB`), and a writer
  for `users.preferred_name` (#62), which has **no standalone fallback** —
  this repo has no notion of an account, so without a host the tool says it
  cannot remember the name.
- `__init__(knowledge_docs=[…])` — Markdown the **host** owns, indexed beside
  `knowledge/*.md` (kuantorflow#310). KuantorFlow passes its own
  `docs/user-guide.md`, which is how Mykola can explain the site's features.
  **This repo describes that app nowhere**, on purpose: it used to, in
  `knowledge/kuantorflow_faq.md`, and that copy drifted until it was answering
  "why can't I add cards?" from a description written before sign-in was
  required to write at all. The app documents itself; we read what it gives us. A path that does not exist is
  skipped in silence, so an older host is a reason for Mykola to know less and
  never a reason for the widget to fail to load.

**Adding a tool**: define it next to `ADD_FLASHCARD_TOOL`, add it to `TOOLS`,
give it a `_run_…` handler returning a **JSON status string** (never raising —
the model relays errors in character), and register it in `_run_tool()`. A
saver that refuses does so by raising; the handler turns that into an error
status. Say in `SYSTEM_PROMPT` when to reach for it, or the model won't.

New optional params are **feature-detected** by the caller
(`inspect.signature`), so the two repos can deploy in any order. Preserve that:
add new capability as optional kwargs, don't break the signatures above.

Mykola knows he is **Claude-powered** and admits it in character (#48); a
symbolic birthday drives his "age" answers.

## The model and the system prompt (#63/#64)

`MODEL = "claude-sonnet-5-5"` since #99, for cost (about 60% less per reply
than `claude-opus-5`). Things about it that are easy to get wrong:

- **Thinking is on when you omit the parameter.** On Opus 4.8 omitting it
  meant *no* thinking. `answer()` asks for `{"type": "adaptive"}` and always
  did; `recap()` turns it off **on purpose** with `{"type": "between_tools"}`
  (`disabled` is a 400 on Sonnet 5.5; `between_tools` takes no other field in
  `thinking` and no effort above high) — its
  `max_tokens` is 1024 and that ceiling covers thinking and text together, so
  a thinking recap can come back truncated or empty, and an empty recap is
  silently dropped by the site.
- **Effort is always sent** (#99). Sonnet 5.5's levels are recalibrated, so
  the API default is not a known quantity: a normal turn runs at
  `CHAT_EFFORT` (medium), fast thinking at `FAST_EFFORT` (low).
- **Thinking blocks go back unchanged.** Within one answer the tool rounds
  append `message.content` as it came, thinking blocks included, and never
  edit an earlier message; Sonnet 5.5 checks that (preserved thinking).
  `test_tool_rounds.py` pins it. Forced `tool_choice` (`any`/`tool`) is a
  400; only `none` is ever sent.
- **The usage line names the model** (`model=`, as the API reports it), so
  the cost report can tell Opus-era lines (no field) from Sonnet ones.
- **A refusal is an HTTP 200**, `stop_reason == "refusal"` with no text. Both
  call sites check for it: `answer()` substitutes `REFUSAL_REPLY` so the
  learner is not left with a blank message, `recap()` returns `""`.
- **An answer is never empty when the tool rounds run out** (#90). The last
  of `MAX_TOOL_ROUNDS` carries `tool_choice` none and `FINAL_ROUND_NOTE` beside
  its tool results, so the model answers from what it has and says what it
  could not get to; without the note, measured live, it promised a tool call
  it could no longer make. Behind that, an answer still empty becomes
  `EMPTY_REPLY`. Both log to mykola.log: `TOOL-ROUNDS-EXHAUSTED` (on
  `mykola.tools`) says how often 5 rounds is not enough, `EMPTY-REPLY` (on
  `mykola.usage`) that the guard fired.
- **He is told which Claude he is.** `_model_guidance()` renders `MODEL`
  through `_model_label()` (`claude-sonnet-5-5` → "Claude Sonnet 5.5") into the prompt,
  so changing the constant changes what he answers — he can never name a model
  he is not running on. Without it he hedges: he knows he is Claude (#48) but
  nothing in a conversation tells him the version, so he says he cannot tell.
  The same block forbids guessing at training dates, benchmarks, or
  comparisons, which he equally cannot see.

The system prompt is built in three pieces so it can be **prompt-cached**:
`_stable_system()` (shared by everyone — the cached prefix),
`_personalization()` (name and hidden languages — must stay *after* the
breakpoint), and `_system_blocks(..., cache=True)` which assembles them.
`_personalized_system()` still returns the whole thing as one string for the
CLI and the tests. Caching is on for `answer()` only: a cached prefix costs
1.25× to write and 0.1× to read, so it pays off across the turns of a chat but
not for a one-shot recap. **Anything you add before the breakpoint must render
identically across a conversation** — check `usage.cache_read_input_tokens` is
non-zero on the second message if you touch it.

**The returned `history` holds each question as the learner typed it** (#88).
The guide excerpts retrieved for a question (`build_user_message()`'s
`<context>` block) are sent with that turn only; stored, they went back with
every later message. `_without_old_context()` strips them from histories saved
before the change. That makes the newest user message differ between the turn
it is answered on and every later one, so the conversation cache (#71) marks
**the end of the stored history** as well as the end of the request
(`_cache_conversation(convo, history_len=)`): the history is byte-identical
from turn to turn, so each turn reads the whole earlier conversation from cache.
Three breakpoints with the system prompt's, of the API's four.

## Run & test

```bash
python agent.py                 # interactive CLI
python test_agent_prompt.py     # persona / prompt / knowledge-base checks
python test_preferred_name.py   # the set_preferred_name tool (#62)
python test_model_and_caching.py  # thinking mode, cache breakpoint, refusals
python test_rag.py
python test_context_out_of_history.py  # #88: excerpts sent once, cache still hits
python test_question_cap.py             # kuantorflow#564: one question is capped
python test_tool_rounds.py              # #90: the last tool round answers, never empty
python test_cards_db_topics.py          # #67: standalone reads topics through topic_id, never pos
```

Tests are plain scripts (not pytest) that assert `SYSTEM_PROMPT` content and
knowledge-base retrieval — update them when you change the persona.

## Conventions

- **`ANTHROPIC_API_KEY`** lives in KuantorFlow's `.env`, not here
  (Kuantor/kuantorflow#667). Mykola runs inside the web app, which loads that
  file first, so this repo's `.env` holds no key. Only a standalone run
  (`python agent.py`, `flask_app.py`) would need one here, ideally a key of its
  own. Own venv.
- **Never commit secrets.** Never duplicate this code into KuantorFlow.
- Copyright guardrail: reference songs by title/theme, never full lyrics.
