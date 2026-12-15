# Keep on a Claude or ChatGPT subscription

## Why

Keep thinks on an Anthropic API key or on a local model. Somebody with a Claude or ChatGPT subscription and no
API account cannot start without opening one, and the readme's $80–200 a month reads as a second bill. Most people
who would try Keep already pay one of the two vendors. The install should ask what they have and run on it.

What each subscription offers (read from the vendors' pages, 2026-12-14):

| They have | Route | Wire | In Keep |
|---|---|---|---|
| Claude Max / Ultra / Team | the plan's monthly API credits ($100 / $200 / up to $500), claimed after 7 days | API key | today's setup |
| Claude Pro (or any Claude plan, on its own limits) | the plan login, through `claude -p` | a `claude` process per call | step 1 |
| ChatGPT Plus / Pro / Go / Business | Codex login, as OpenClaw and Hermes do by default | `chatgpt.com/backend-api/codex/responses` | step 2 |
| ChatGPT Pro ($100 / $200 / $500) | the plan's monthly API credits, equal to its price | API key, `api.openai.com/v1/responses` | step 2 |
| the same ChatGPT plans | Sign in with ChatGPT (OpenAI's documented route for open-source local apps) | `api.openai.com/v1/responses` | later, same backend |
| nothing | Anthropic API key, or local on a Mac that carries it | — | today's setup |

## What the user sees

### The installer's question

The "AI model" step asks what they have instead of cloud or local:

```
What should Keep think with?

  1  I have a Claude Max, Ultra or Team plan
     Will use an API key that the plan's free monthly credits pay for.
     Runs on an Opus/Fable hybrid: the fastest and most capable option.
  2  I have a Claude Pro plan
     Your plan's own limits, through Claude Code.
     Slower and without Fable, but still an excellent option.
  3  I have ChatGPT Plus, Pro or Business
     Your plan's own limits, through a ChatGPT sign-in. Very capable.
  4  I have an API key
     Anthropic or OpenAI, pay as you go.
  5  I want local AI, set up for me
     Qwen 3.8 27B on this Mac: an 18 GB download, 100% local AI.
  6  Custom setup (advanced)
     Any other model or server. You'll need to edit config.yaml yourself.

Choice [1]:
```

5 is shown where the Mac can carry the model (the gate in `AiChoice.missing`); any other machine is asked
the other five. 1 is today's `AnthropicKey` flow, which already explains the credits. 4 takes either vendor's
key and tells them apart by the prefix. The custom setup is for whoever writes the model into config.yaml
themselves — a backend the question does not name, a server of their own: the installer does everything
else, writes a config that names no model and ends without starting Keep. `KEEP_AI` takes the answers by name
(`anthropic`, `claude_plan`, `chatgpt_plan`, `openai`, `local`, `manual`; `cloud` still means `anthropic`), and
`ai_choice` reports them.

### The limits, in the console

On a plan route the Dashboard tab shows one box where the API cost stands today:

```
Plan  Claude Pro
5 h    ██████░░░░  62%   resets 14:20
Week   ███░░░░░░░  31%   resets Mon 09:00
```

A window that is full says so, and the chat gets one line when a request is refused for it: which limit, when it
resets. Nothing else is built for the first version — no app tile, no command for the model.

## Decisions

- **One switch for the whole install.** A root key `cloud_backend` beside `local_backend`: `anthropic` (the
  default, today's tiers), `claude_plan`, `openai`, `chatgpt_plan`. Each is a preset of `_TIER_DEFAULTS` in
  `assistant/llm/__init__.py`; an `ai.<tier>` block still wins, and `local_backend` still wins over both.
- **Claude plan tiers.** Opus for `fast`, `smart`, `autonomous_action` and `memory_curator`; Sonnet for `vision`,
  `photo_indexing` and `cache_auditor`; Haiku for `photo_backfill`. No Fable: a Pro plan has none, and in `-p`
  mode Claude Code bills it to usage credits without asking.
- **Keep never spends usage credits unasked.** When Claude Code reports that a request drew on paid extra usage,
  the route stops and says so; `claude_plan.extra_usage: allow` lifts it.
- **One OpenAI backend for three credentials.** A new `OpenAIResponsesLLM` on the Responses wire; an API key, a
  Codex login (`ChatGPTPlanLLM`, a thin subclass) and later Sign in with ChatGPT differ in the token and the
  address only. `ChatGPTLLM` (chat
  completions) stays what Grok, OpenRouter and the local OpenAI-compatible servers are built on.
- **Codex login first, not Sign in with ChatGPT.** It signs in by device code, so it works on a server without a
  browser, and its quota can be read (`backend-api/wham/usage`); OpenClaw shows no quota for the other. The other
  is the route OpenAI documents for apps like Keep, so it follows on the same backend if the first is closed.
- **The first-run raise of the photo backfill to 36 months is skipped on a plan route.** Thousands of calls out
  of a limit the user shares with their own Claude or ChatGPT.
- **Video stays Gemini's**, on any route, with its key or undescribed.

## What is not known yet

Each is settled by step 0 before the code that depends on it.

1. **How `claude -p` takes Keep's history.** Settled, see "What the Claude spike found".
2. **What the prompt cache does there.** Settled, the same.
3. **What a plan carries.** Still open: it takes a Pro and a Plus login to measure. Anthropic publishes multiples, no numbers. Hermes measured about $6.50 of Sonnet at
   list price per 5-hour window on Pro, and `claude -p` drawing the window about twice as fast as the interactive
   CLI unless the caller names itself.
4. **What the Codex address accepts.** Settled, see "What the ChatGPT spike found".
5. **The terms.** Still open. Neither vendor's pages say an unattended server may run on a plan login. The
   installer's sentence "an API key is the only way to use it without breaking Anthropic's terms of service" is
   gone and the installer now says nothing about terms; the readme has one sentence — the routes sign in the way
   Claude Code and Codex do, neither vendor documents them for an always-on assistant — which is the
   maintainer's to reword.

## Steps

### 0. Two spikes, no product code

Scripts in a scratch folder, against the maintainer's own accounts.

- **Claude**: a Keep-sized prompt and a ten-turn history through `claude -p` (`--tools ''`,
  `--system-prompt-file`, `--setting-sources ''`, `--max-turns 1`, stream-json both ways, the API-key variables
  dropped from the child). Measured: the start-up cost per call, the cache-read share on the second and later
  calls for each way of sending the history, an image block answered by Sonnet and by Haiku, the
  `rate_limit_event` frames and the `get_usage` probe, the percent of the 5-hour window one typical day of Keep's
  log would take, and the same under a caller name of Keep's own.
- **ChatGPT**: the device-code login, one call with Keep's prompt and one with an image through the Codex address,
  the model list, `wham/usage`.

Go on with a route when a follow-up call reads at least 80% of its input from the cache and a day of chat alone
fits the smallest plan's week. Otherwise the route is offered for Max and Pro-$100 plans only, or not at all.

### What the Claude spike found

Run 2026-12-14 on Claude Code 2.1.346 and a Max 20x login, with this install's prompt (34K tokens with a
ten-turn history) on Opus.

- **A call costs about 0.15 s** over the API's own time: the process is up in 0.1 s, the first token of a
  34K-token request arrives in under a second.
- **The history goes in as frames**: each earlier user turn with `shouldQuery: false`, acknowledged by a
  zero-turn result, each assistant turn as it was, the last user frame queries. Undocumented, and it works.
- **Out of the box only the system prompt is read from the cache**; the history is written again on every call.
  Two things fix it, and a follow-up call then reads 99%:
  - a **fixed working folder**. Claude Code puts an environment note naming the folder after the first user
    message, so a fresh temp folder per call changes the prefix there;
  - a **cache marker of our own on the last block of the history**. Claude Code passes it through. It places
    three itself (two in the system prompt, one on a date line after the query), so ours is the fourth and last.
- **The volatile sections belong in the first frame, not in the system prompt.** A change at the end of the
  system prompt rewrote all 34K tokens; with the volatile part as the first user frame the stable 16K were still
  read. That is what `ClaudeLLM` gets today from its system breakpoints.
- **Every write is at the one-hour tier** (twice the input price). `CLAUDE_CODE_PROMPT_CACHE_TTL=5m` is the
  switch for a follow-up round, whose tail nothing reads later.
- **What Claude Code adds** is about 580 tokens: a line saying the model is a Claude agent built on the Agent
  SDK, the environment note (folder, platform, shell, two cautions about downloaded files, the model's name), a
  reminder holding the account's email address, and today's date. Keep needs no relay in front of the API: with
  no tools there is one request per process.
- **Images work** as base64 blocks, on Sonnet and on Haiku.
- **The limits are there to read**: every call carries a `rate_limit_event` (the window, its utilization and
  reset, whether paid usage is being drawn), and a `get_usage` control request answers without a model call —
  the weekly percent, the Fable week, the 5-hour window where the plan has one, the extra-usage state.
- **`CLAUDE_CODE_ENTRYPOINT=keep` reaches the request** as the caller's name. Whether it halves the draw, as
  Hermes measured, could not be read here: this account has no 5-hour window and other sessions share its week.

Not settled: what a Pro plan carries. It takes a Pro login to measure.

### What the ChatGPT spike found

Run 2026-12-14 with a Team plan's login and the same prompt (23K tokens on this tokenizer).

- **The device-code sign-in works** with the Codex client id, and nothing is installed: a code typed at
  `auth.openai.com/codex/device`, then tokens. The plan's name is in the token's claims.
- **The address takes a prompt of our own** and answers it as Keep's — the reply to the test prompt was a Keep
  command. `originator` and `User-Agent` name Keep.
- **Thirteen models are listed** (`/models`); GPT-6.3 Astra, 6.2 Sol, 6.1 Terra and 6 Luna each answered, and each
  takes images. Astra's window is 272K, Sol's 500K.
- **The first token of the 23K prompt on Astra came after about 2 s** at low effort.
- **Caching needs three things**, and a follow-up call then reads 99%: the `prompt_cache_key` field, the
  `session_id` and `x-client-request-id` headers (without them nothing is read), and **the prompt as a
  `developer` message at the head of `input`**. With the prompt in `instructions` a growing history read 3K of
  23K tokens. The cache is by prefix, so the stable part goes first and the volatile part in a message after it.
- **The limits are there to read**: `backend-api/wham/usage` gives the 5-hour and weekly percent with their
  resets, the plan and the credits, and every answer carries the same as `x-codex-*` headers.
- About 570K input tokens of test calls on Astra, most of them uncached, moved this Team plan from 0% to 1% of
  its 5-hour window and from 1% to 2% of its week. The meter counts whole percents, so that is one coarse reading.

### 1. The Claude plan route — built

- `assistant/llm/ClaudeCodeLLM.py`, a `ClaudeLLM` subclass: one `claude` process per completion in
  `cache/claude_code/`, the stable part of the system prompt as a file and the volatile part leading the first
  frame, the history as frames, one cache marker of ours, thinking summaries through `CLAUDE_CODE_EXTRA_BODY`,
  `cancel()` killing the process group, at most three at once — bulk calls (photo indexing) hold two of the
  three at most and stand behind a waiting chat. Batch calls go out as ordinary ones. `LLMUsage`
  has a `plan` flag: the list-price figure is kept for comparison and never called spend.
- `common/ClaudeCli.py`: the binary, `claude auth status`, the child's environment, the `get_usage` probe and a
  one-word proof. `CodeQualityMaintainer` finds the binary through it.
- The root key `cloud_backend` and its presets (`CLOUD_BACKENDS` in `assistant/llm/__init__.py`), documented in
  `config.example.yaml` beside `local_backend`. `claude_plan.extra_usage` is typed by the owner alone, and
  `config_set` refuses a Fable model for a tier while it is not `allow`.
- A refused request raises `LLMUnavailable`; the chat shows its sentence — which limit, when it resets.

What building it found beyond the spike:

- **Anthropic refuses a 5-minute marker in front of Claude Code's one-hour one.** So an ordinary request runs at
  one hour throughout; `CLAUDE_CODE_PROMPT_CACHE_TTL=5m` turns a whole process to five minutes and still reads
  what a one-hour call wrote, which is what a follow-up round uses.
- **Our marker never sits on the asking turn.** Claude Code puts its reminder in front of that turn only, so the
  turn reads differently once it is history. The cost: each user turn is written twice.
- **No output cap of our own**: a lowered one makes Claude Code ask three more times.
- Second calls read 99.3% on Opus, Sonnet and Haiku; first token on Opus after 2 s warm, 3–4 s cold; replaying
  forty history turns costs 0.16 s.
- Not seen live: a plan-limit refusal. Its handling follows the shapes Hermes's plugin handles and is covered
  by unit tests only. It is written to fail open: a refusal that names no reset blocks the route for fifteen
  minutes, not until a guessed window's reset, and a newer reading with room lifts a block.

### 2. The OpenAI routes — built

- `assistant/llm/OpenAIResponsesLLM.py` (an API key, `api.openai.com/v1/responses`) and `ChatGPTPlanLLM.py`
  (the Codex address on the sign-in): streaming, images, reasoning effort (medium for a chat, high for the check
  and the curation), usage and price; the prompt as `developer` messages, stable part first, with a cache key and
  a session id per install. Both presets run chat, the checks and the curation on GPT-6.3 Astra, a picture and
  a new photo on GPT-6.1 Terra, the photo backlog on GPT-6 Luna; all three ids exist at both addresses.
- `common/ChatGPTLogin.py` (in `common`, so the installer signs in through the same code): the device-code
  sign-in, the tokens in `cache/oauth/chatgpt.json` (owner-only, in the wipe and the backup), refresh on use, the
  usage address, a one-token proof. `chatgpt_login` in the `setup` toolkit, and `//chatgpt_login` for an install
  whose sign-in is gone and has no model left to ask.
- Follow-up calls read 98–99% on the plan route and on the API key. One follow-up in the tests read nothing, for
  no cause found; OpenAI's cache is best effort.
- Not seen live: a limit refusal (429). Its body is coded from the Codex CLI's handling. A model the plan does
  not include is refused for that model alone.
- The model's `chatgpt_login` does not replace a working sign-in: that takes the owner's `//chatgpt_login`.

### 3. The limits — built

- `assistant/PlanUsage.py`: the windows of the route in use as plain values, handed over by the backends on
  every call (Claude Code's `rate_limit_event`, the `x-codex-*` headers) and fetched in the background when a
  reading is five minutes old and somebody asks (`get_usage`, `wham/usage`).
- A `plan` box in `assistant/Dashboard.py`, in `snapshot()` for the apps, drawn by the console's Dashboard tab
  where the API cost stands on a key.
- Background work gives way at 80% of a window (`PlanUsage.GIVE_WAY_PERCENT`): the periodic check, the nightly
  curation (asked again each hour), photo indexing (its items stay queued) and, on a Claude plan, the nightly
  code-quality run. A wake-up the owner scheduled and a watch item's due time still run: those are the owner's
  own asks, and so is a picture somebody sent, which is described at once. The reason is logged and shown in
  the box.
- The first-run raise of the Photos horizon to 36 months is skipped on a plan route.

### 4. The installer and the readme — built

- `common/install/AiChoice.py` asks the question above. `ClaudePlan.py` installs Claude Code where it is
  missing, runs its login and proves the route with a one-word call. `ChatGPTPlan.py` shows the device code,
  waits and proves the same way. `OpenAIKey.py` checks an OpenAI key with a one-token call. `InstallConfig`
  writes the `cloud_backend`.
- A plan route that fails says why and asks the question again — somebody with only a ChatGPT plan has no
  Anthropic key to fall back on. After three rounds, or without a terminal, the install goes on with an API key.
  Named by `KEEP_AI`, the failure is the install's.
- The readme's "Select your AI" is the table of what you have and what Keep then runs on.
- `tools/clean_install_test` takes the new `KEEP_AI` values. A plan route needs a person to sign in, so not
  with `--unattended`.
- Not run for real: Claude Code's own installer, `claude auth login`, and the question on a real terminal.
  A clean-Mac run of options 2 and 3 with a person at the keyboard is the check still owed.

### What the prompt suite says

`fast/` once through (65 tests), 2026-12-14, on the maintainer's own logins:

| Route | Model | Passed | Wall time |
|---|---|---|---|
| `chatgpt_plan` | GPT-6.3 Astra | 63 of 65 | 37 s, six workers |
| `claude_plan` | Opus 5.5 | 65 of 65 | 60 s, four workers |

The suite resets the dialog for every test, so its asking turn carries the 28K-token toolkit result and that
first run read only 47% from the cache. `ClaudeCodeLLM` now splits that turn as `ClaudeLLM` does
(`TEST_SUITE_CACHED_TAIL`), and a worker's second test on reads 99.9%. Production requests were never affected.

The same run after the review's fixes: 63 of 65 and 65 of 65 again, the Claude route reading 94% from the cache
over the whole run. Both misses on Astra were garbled transcripts it answered with a question instead of
dismissing.

One more coarse capacity reading: the day's work on the ChatGPT route — two suite runs and the live checks —
left the Team plan at 20% of its 5-hour window and 5% of its week.

## Not in this plan

- Sign in with ChatGPT (a third credential on step 2's backend).
- A Max plan's own limits as the overflow when its API credits run out — two budgets for one install.
- The limits in the app (the `plan` box is in the dashboard's snapshot already), and anything the model is told
  about them.
- Measuring what a Claude Pro and a ChatGPT Plus plan carry, and whether Claude Code's caller name changes the
  draw: both need a login of that plan.

## Sources

- Anthropic: [plans](https://claude.com/pricing), [monthly API credits](https://support.claude.com/en/articles/17154008-monthly-api-credits-for-max-ultra-and-team-plans), [the Agent SDK on a plan](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan), [usage credits](https://support.claude.com/en/articles/12429409-manage-usage-credits-for-paid-claude-plans), [model configuration](https://code.claude.com/docs/en/model-config)
- OpenAI: [plan usage in open-source apps](https://developers.openai.com/siwc/token-sharing-open-source), [its preview limits](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations), [API credits for subscribers](https://developers.openai.com/api/docs/guides/chatgpt-api-credits), [Codex pricing](https://learn.chatgpt.com/docs/pricing)
- How others do it: [Hermes's Claude plugin](https://github.com/NousResearch/hermes-official-plugins/tree/main/claude-subscription-directsdk) (the flags, the cache findings, the metering measurements), [OpenClaw's OpenAI authentication](https://github.com/openclaw/openclaw/blob/main/docs/providers/openai/authentication.md)
