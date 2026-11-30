# What a spoken request is doing: command rows and a spoken filler

## Why

A spoken request that needs a lookup is silent and blank until the answer comes: the app's voice
mode shows the utterance and then nothing, for as long as the command and the follow-up round
take. The text chat shows every command as a row; voice shows none.

Two things close the gap:

- **Command rows** on the voice screen, as the chat draws them.
- **A spoken filler** ("Let me check...") the moment the lookup starts.

```
<user>  Hey, logs looking good?
<ai>    Reading the log              ← the line appears, "Let me check..." is spoken
        Hey! Yes, the logs look good.
```

## Where voice mode is today

The app's voice mode does not speak the App interface. A turn is `GET /stream` (the reply's audio,
raw PCM, in the response body) beside `GET /stream_text?request_id=…` (NDJSON: `user`, `token`,
`ping`, `done`). It stays there: one request goes out per partial transcript and most are killed,
which a persisted chat log shared by every phone cannot carry, and the text has to belong to that
one request.

Commands are missing because `ChannelProfile.VOICE_TO_VOICE` has `command_notifications=False`
(`CommandProcessor._echo_command` returns early) and `/stream_text` carries tokens only.

The old filler — the recordings in `res/thinking/<lang>/`, played by `PlaySound.playsound_thinking`
when a `<thinking>` tag opens — reaches the server's own speakers only, and its trigger never fires
on a model that thinks on its own (Fable, Opus 5, Sonnet 5).

## 1. Command rows

**The line.** `/stream_text` gets one more type, sent when a command starts and again when it ends:

```json
{"type": "command", "item": {"id": "…", "kind": "command", "at": 1796041398.6, "order": 1, "text": "Reading the log", "state": "running", "detail": ""}}
```

`item` is the app chat's `command` item (`APP_CHAT_PLAN.md`) without `result` and `images` — a
voice row is not tapped — so the app decodes it as its `ChatItem`: `at` is when the command
started, `order` rises from one command to the next. The same `id` on both lines; the second
carries `state` `done` or `failed` and the `detail`.

**The server.** Nothing new is worded: the text is `Commands.echo_text`, the ending is
`describe_completion`. A voice request with a `request_id` gets an echo handle of its own kind
(`CommandEcho.StreamEcho`), which publishes to the request's text stream, and the two places that complete an echo
(`CommandProcessor._run_echoed`, `Commands._run_one`) complete it as they do a chat's. A request
without a `request_id` (the outposts) has no row, as today.

A command starts only past the turn gate (`wait_so_that_response_timing_is_natural`), so a
speculative request never shows a row.

**The app.** Kept plain: the voice screen's looks are the next step, not this one.
`TextStreamClient` decodes `item` as the chat's `ChatItem` and hands it on; `VoiceTranscriptView`
shows each command as one small dim line of its text above the reply's text — no glyph, no timer,
no detail, and nothing redrawn when it ends (a line of the same id is not added twice).
`clearReply` drops the lines with the text when a request replaces the one before. An older build
ignores the line.

The wire still carries the chat's item with its state and detail, so the prettier screen can draw
the chat's `CommandRow` from it without a change to the server.

## 2. The spoken filler

**When.** A stop-and-wait command (`Commands.is_stop_and_wait` — its result comes in a follow-up
round) starts running, it is the first of the turn, and nothing has been spoken in the turn. After
such a command the model writes nothing more in that round, so the filler never meets a reply;
"turn on the lamp" gets none. One filler per turn.

**What.** A phrase of the request's language, picked at random from its list, never one of the
last three. The lists are text, one file per language (`res/fillers/<lang>.txt`, one phrase a line;
the lists are at the end of this plan). The language is the subtag of the request's `lang`; `nb`
and `no` both read the Norwegian list; a language without a list gets silence.

**How it sounds.** The phrase is synthesised by the request's own voice
(`dialog_manager.voice`), so it matches the reply. `CachedVoiceSynthesizer` keeps each phrase's
audio after its first use; nothing is warmed ahead.

**How it leaves.** The command worker marks the filler due (`RequestProcessor.command_started`)
and the round's text feed (`_text_only`) hands the phrase to the round's synthesizer as if it were
reply text: a round that ends in a stop-and-wait command has no sound of its own, so the filler is
its audio. A stream that ends before the worker has taken the command past the turn gate keeps
the feed open until it has. From there on it is a reply's audio — the app gets it in `/stream`, a
server-sound request on the server's speakers, the outposts are muted first.

**What it is not.** It is not part of the reply: not in the history, not in `llm_response`, not a
`token` on `/stream_text` — on the screen the command row is what stands for it.

**The old filler goes** in the same change: `res/thinking/`, `PlaySound.playsound_thinking`,
`ServerPlayback.play_thinking_filler`, `DialogManager.notify_thinking_started` and its call in
`CommandProcessor`. Left in, a model that still writes a `<thinking>` tag would speak two fillers.

## Order

1. Server: the `command` line. Nothing changes for a current app build.
2. Server: the filler. Heard in the current app build without a release.
3. App: the rows.

## Tests

- A voice request with a `request_id` whose round runs a command publishes a running and an ended
  `command` line with one id; without a `request_id`, and for a killed request, none.
- The filler is due for a first stop-and-wait command with nothing spoken, and not for a command
  that is not stop-and-wait, a second one in the turn, a round that spoke before the command, or a
  language without a list.
- The filler's audio is delivered and its text is in neither the history nor the text stream.
- Every list file has more phrases than a pick leaves out, each ending in an ellipsis, and no two alike.

## Not in this plan

- **Voice turns in the chat list** (`APP_CHAT_PLAN.md`, phase 4). Once they are, the rows can come
  from the transcript and the `command` line is what goes.
- **A command that waits for an approval.** It is asked in the chat, the console or Telegram, never
  on the voice screen, where it looks like silence.
- A switch to turn the filler off.
- **The voice screen's looks.** The command lines are plain text here; rows with a glyph, a timer
  and an ending come with the screen's redesign.

## The lists

Written in each language, not translated; informal address; each ends in an ellipsis, so the voice trails off
instead of stating it. Spanish and Portuguese are worded for
both sides of the Atlantic, since regional variants share a list.

- **en** — Let me check... · One moment... · Let me take a look... · Just a second... · Hang on a sec... · Let me see... · Give me a moment... · Okay, checking now... · Hmm, let me look... · Bear with me...
- **sv** — Vänta, jag kollar... · Ett ögonblick... · Jag ska se efter... · Två sekunder bara... · Nu ska vi se... · Häng kvar lite... · Låt mig titta... · En liten stund... · Mm, jag kollar...
- **no** — Et øyeblikk... · Jeg skal sjekke... · La meg se... · To sekunder... · Vent litt... · Jeg tar en titt... · Nå skal vi se... · Bare et sekund... · Det finner jeg ut... · Et lite øyeblikk...
- **da** — Et øjeblik... · Jeg tjekker lige... · Lad mig se... · Lige to sekunder... · Vent lige lidt... · Jeg kigger på det... · Nu skal vi se... · Bare et sekund... · Det finder jeg ud af... · Jeg ser lige efter...
- **de** — Moment, ich schau mal... · Einen Augenblick... · Ich sehe kurz nach... · Sekunde, bitte... · Mal sehen... · Ich schau gleich nach... · Kleinen Moment noch... · Das prüfe ich kurz... · Warte kurz... · Gleich hab ich's...
- **nl** — Momentje... · Ik kijk even... · Even kijken... · Een ogenblik... · Ik zoek het op... · Wacht even... · Ik ga het na... · Eén tel... · Even checken... · Komt eraan...
- **fr** — Un instant... · Je regarde ça... · Laisse-moi vérifier... · Deux petites secondes... · Voyons voir... · Je jette un œil... · Attends, je vérifie... · Ça arrive... · Je m'en occupe... · Une seconde, je regarde...
- **es** — Un momento... · Déjame ver... · Ahora lo miro... · Dame un segundo... · A ver, a ver... · Déjame revisarlo... · Espera un momentito... · Enseguida te digo... · Lo miro ahora mismo... · Un segundito...
- **it** — Un attimo... · Fammi controllare... · Do un'occhiata... · Un secondo solo... · Vediamo un po'... · Controllo subito... · Aspetta un momento... · Guardo subito... · Dammi un istante... · Ora verifico...
- **pt** — Um momento... · Só um instante... · Vou verificar... · Já vejo isso... · Um segundinho... · Vamos ver... · Vou dar uma olhada... · Espera um pouco... · Já te digo... · Deixa ver...
- **pl** — Chwileczkę... · Już sprawdzam... · Zaraz zobaczę... · Sekundkę... · Daj mi chwilę... · Zobaczmy... · Już patrzę... · Moment, sprawdzę... · Poczekaj chwilę... · Zaraz to sprawdzę...
