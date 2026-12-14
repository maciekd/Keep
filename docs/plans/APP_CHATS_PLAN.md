# The app's chats

Status: built 2026-12-08, all three steps. Seen: the app in an iPad simulator against the real
`/app` routes over a made-up list — the tab's days and rows, the chat in progress alone in the
chat pane, an archived chat fetched and shown with its title and the way back, the screen empty
after the button (pressed on the server's side: the simulator takes no touches from a script).
The idle pass ran once on the real `smart` tier over a made-up list: it cut at the change of
subject and joined a follow-up written five hours later to its chat. Not yet seen: a tap on a
row or on the button, a phone, a Mac, and any of it against a running Keep.

The search (2026-12-09, "Searched" below), seen in an iPhone and an iPad simulator against the
real `/app` routes over a made-up list with six archived chats: the round button right of the
tabs on both, the hits with what was found marked, an archived chat fetched and the pane gone
to the message found, which is marked. Opened by a launch hook, since the simulator takes no
touches: not yet seen are a tap on the button or a hit, typing, the phone's keyboard under the
system's field, a Mac, and the first start of a real install taking its chat files in.

The return (2026-12-09), seen in an iPhone simulator against the real `/app` routes over a
made-up list: launched over a chat five hours old the app opened on an empty pane and the
server started the chat; launched over the same with a message of Keep's waiting, it showed the
chat with the message under "New" and asked nothing. Not yet seen: back from the background on
a phone, a Mac made active, a message sent from the empty pane before the server answered.

## Why

The app's chat is one list that never ends, and the menu's Chat tab is an empty page
(`APP_MENU_PLAN.md`, "What the Chat tab lists"). People do not start conversations with Keep —
they keep typing into the one they have. So the server cuts that one list into chats by itself:
by the time that passed between two sittings and by what was talked about, each with a title. The tab
lists them, and a button starts one by hand.

This is the app subsystem's alone (`interfaces/app/`). The dialog history, the memory and what
the model is sent do not change: a chat is how one user's list is cut up for reading, and
nothing the assistant knows of. A new chat does not clear what Keep remembers of the last one,
and what was said by voice or in Telegram is in no chat.

## What the user sees

- **The chat screen shows one chat**: the current one, the last of the list. Scrolling up ends
  at its first message. When the server starts a chat — the user writes after a long pause,
  Keep sends something into a quiet list — the screen is that chat's from then on, and the one
  before it is in the Chat tab.
- **A new-chat button**, top right of the chat's bar: an empty screen, and the chat that was on
  it is the first row of the tab.
- **Coming back after half an hour, the app opens on an empty chat** (added 2026-12-09): the chat
  that was on screen had nothing new in it for that long. Something Keep sent meanwhile is on
  screen instead. An empty chat shows the title of the one before it, and a tap opens that.
- **The Chat tab lists the chats**, newest first under day headings, each a title and a time. A
  tap puts that chat in the chat pane, with its title in the bar and a way back to the current
  one. Side by side (a Mac, an iPad) the list stands beside the chat and marks the one shown.
- **An earlier chat is for reading.** What is sent from its page lands in the current chat, and
  the screen goes there with it. The assistant, which knows nothing of chats, is told which one
  it was typed under (added 2026-12-14): the message names the chat (`chat` on `/app/send`), the
  turn reads `[Under the chat "Trip to Lisbon" of 3 Dec, which ended: "…"]` over it — the title,
  the day of the chat's last item and how the last thing said in it begins, the `said` of its
  row — and the bubble carries those last words as its quote. A message that is a reply to one
  of that chat's keeps its own quote, and the line then ends at the day.
- **A title** is the first line of the chat's first message until the server has read the chat,
  and a few words about its subject after. A chat with nothing in it is "New chat". The server's
  notice that it is up again is a title only while nothing else is said in the chat: the first
  message after it takes its place.

## What a chat is

A chat is a stretch of one user's transcript: the items whose `order` is at least the chat's
`start` and under the next chat's. The transcript stays one ordered log (`Transcript.py`), no
item is moved or rewritten, and the order is the order things happened in. A cut is a new
`start`; two chats merged is one `start` taken away.

A chat may start only at a **block start**: a `user` item, or an item Keep puts in the list
while no reply is being written there (a `post_message`, a finding of the check, a photo sent
unasked). A cut therefore never falls between a message and its reply. The transport says which
items those are (`_Turns.replying`), and `Chats` keeps their orders for the stretch that can
still be recut.

Each user of the app has chats of their own, as each has a transcript of their own.

## When a chat starts

**By the clock, in code.** A chat is quiet `QUIET_SECONDS` (30 minutes; 4 hours until
2026-12-09, shortened with the return) after the user's last
message or thumb in it. The first block start after that opens the next chat, whoever it is
from. A chat the user has not written in is not quiet that way: what Keep sends collects in
it, and their answer to it stands under what it answers, whenever it comes. Such a chat takes
what Keep sends for `UNANSWERED_SECONDS` (a day) from its start; the first thing Keep sends
after that opens the next. Without it the list of somebody who reads and never writes would be
one chat that never closes, and the log — trimmed only of archived chats — would grow for good.

**By the button.** `POST /app/chat` puts a `start` at the end of the log. The chat is empty
until something arrives. Pressed again while it is empty, it is the same chat. While a reply is
being written the button is refused (409), since the rest of that reply would land in the new
chat.

**By the return** (added 2026-12-09). The clock's cut falls at the user's next message, so an
app opened after the quiet showed the old chat until they wrote, and swapped the screen under the
message just sent. The app now says when it comes on screen — launched, back from the
background, on a Mac made the active app — with `POST /app/chat` and `returning`, and
`Chats.returned` starts an empty chat when the one in progress has had no item and no thumb for
`QUIET_SECONDS`, measured from its last item whoever it is from: what Keep sent an hour ago is
not left behind. Not while a reply is being written. The chat is empty as the button's is, but
its origin is `return` and the idle pass may take the cut back: a follow-up written into it is
joined to the chat before, which the button's never is.

The app does not wait for the answer (`ChatModel.arrived` there). The stream's `chats` line
carries `quiet`, the server's `QUIET_SECONDS`, which the app keeps on disk; coming on screen
over a chat whose last item is that old, it draws an empty pane at once — a chat the server
has not made yet — and asks once the stream is live and it has heard everything it missed. The
server stays the one that cuts:

- the `chats` line names another chat in progress — the server's own cut, or the answer to the
  return: the empty pane is that chat's, and nothing moves on screen;
- an item arrives after the ones the app held — Keep wrote while the app was away, or the
  server did not cut: the empty pane goes and the chat in progress is back, with what is new;
- the answer names the chat that was in progress: the same;
- a message sent before any of that carries `returning` too, and `submit` applies the rule
  before it adds the message, so it lands in the chat the app drew it in whether the first
  request arrived or not.

An app whose server sends no `quiet` does none of this, and a server asked by an app from
before the return never hears `returning`.

**By what was said** — the idle pass, below.

## The idle pass

The one step that asks an LLM. `IDLE_SECONDS` (10 minutes) after a user's last message, with no
reply being written in their list, `ChatSplitter` reads what they wrote since its last run and
answers three things: where a subject ends and another begins, whether the stretch opens with
the previous chat's subject, and a title for each chat.

- **What it reads**: the blocks of the stretch, numbered, each the user's text or Keep's unasked
  message and the reply as plain text, cut short, with their times and a mark on the ones the
  button started a chat at. No command, no result, no thinking. Before them, the last blocks
  of the previous chat when that is still open to a merge. `MAX_BLOCKS` (60) at most: of a
  longer stretch, the last.
- **What it answers**: JSON, the chats of the stretch in order — the number of each one's first
  block and its title — and whether the first continues the previous chat.
- **What the code takes from it**: cuts at block starts of the stretch only, a title as one plain
  line of `TITLE_CHARS` (60) at most. A cut the button made stays, and an answer without it is
  refused whole — the cuts and the first-line titles then stand, and so they do when the model
  gives no answer or a chat started while it read. The stretch is then read by a later run.
- **What it never touches**: anything before its last run but the one chat in front of the
  stretch, and no chat that is archived. A chat it has titled keeps its cuts for good.
- **When it runs**: only for a stretch with a message of the user's in it. An away user's list,
  filling with what Keep sends, costs nothing.
- **On**: the `smart` tier — the model the chat itself runs on, so there is no tier or config key
  of its own and it follows whatever the install chats with, a local backend included. A direct
  call with a short prompt of its own, as `CacheAuditor` makes one on its tier — not a request of
  the assistant's, so it waits for nobody and nobody waits for it.

Without the pass — no key, a backend that is down — the feature is whole: chats start by the
clock and the button and are titled by their first line.

The pass goes by the user's silence and not by whether an app is listening: a Mac's app holds
its stream for as long as its window is open and is never away. A phone's is in the background
before the ten minutes are over and finds the chats cut when it returns. On a screen
that stayed open, a cut takes what is above it off the screen and into the tab, and a merge
puts the previous chat back above.

## Kept forever

Today the log holds 500 items and seven days, and what it drops is gone with its pictures.
Chats are kept for good:

- **A chat is archived** once it is closed (not the last one) and nothing of it is unfinished,
  and either the pass has been over the chat after it — its one chance to join the two — or
  `SETTLE_SECONDS` (24 hours) have passed since its last item. Its items are then written once
  to the list's archive and never change again: no cut, no title, no item. In order: a chat
  waits for the ones before it.
- **The log is trimmed a whole chat at a time, and only of archived chats.** So the log always
  begins at a chat's start, nothing is dropped that no archive holds, and the cap (500 items,
  seven days) is what is aimed at, not a limit: the chat in progress is always whole.
- **The pictures, videos and command results stay**: a trim no longer deletes the files its
  items name. They go only with a user who leaves (`Transcript.drop`) and with `//wipe`.

`cache/app_chats/<owner|user id>/index.json` is a user's chats — each one's `id`, `start`, `at`,
`last`, `title`, how it began (`first` of a list, `clock`, `button`, `pass`, `return`), what was said last in
it and by whom (`said`, `by`) and whether it is archived, with the block starts of the stretch not yet archived, how far the pass has read and
the highest `order` seen — and `chats.db` beside it the archived chats' items (`ChatArchive.py`:
a SQLite file per list, each item under its `order`, with the index a search reads; until
2026-12-09 a `<chat id>.json` per chat, which the first start takes in — written, read back
and only then deleted). `Backups.py` lists the folder for `//wipe` and the backup. The orders
never start over: a transcript whose file was lost goes on counting from the highest the index
or the archive holds.

## Searched

The app has a search field (2026-12-09): what is typed there is asked of `GET /app/search`,
and the answer is the messages and the chat titles of that user's list that have it — the
archived chats included, which the app does not hold.

- **What is read** of an item is what somebody wrote (`AppTransport.said`): the user's message,
  Keep's reply or notice, a picture's caption. Not the thinking, the commands, nor a question's
  card — and so never a secret's.
- **What answers**: every word of the question has to begin a word of the text, whatever the
  case and the accents ("forsak" finds "Försäkringen"). A question under two letters asks
  nothing. Newest first — a search field is not asked what is most relevant.
- **A chat's title** is a hit of its own (`kind` `chat`, no item) only while none of the chat's
  items answers: a title is usually the first line of its first message.
- **Where it is found**: the archived chats through an FTS5 index in `chats.db`, written in the
  same step as the chat; the chats still in the log by reading their items (`Query.finds`).
  Both read a text through one folding (`ChatSearch.words`), so a message is found alike
  before and after its chat is archived. The dialog history's own index (`history_fts`) is not
  used: it is one for the household, mostly feeds, holds a reply as the model wrote it, and
  knows of no chat.
- **A hit** is an item's id inside a chat's: the app opens the chat (`GET /app/chat/<id>`, as
  for any earlier chat) and goes to the item.

**The first start** on a log from before chats cuts it by the clock rule, replayed over the
items' times, and leaves the titles to the first pass.

## The wire

Added to `APP_CHAT_PLAN.md`'s; nothing of it changes. A chat on the wire:

| Field | |
|---|---|
| `id` | never reused; the earlier of two merged chats keeps its own |
| `title` | `""` for a chat with nothing in it — the app words that |
| `start` | the `order` of its first item; for a chat with nothing in it, one no item has yet — it becomes its first item's when that arrives |
| `at`, `last` | when it started, when its latest item appeared |
| `said`, `by` | how the last thing said in it begins — one line, 120 characters at most — and who said it (`user`, `keep`); both `""` for a chat nothing was said in. The line under the chat's name in the app's list: the `chats` line is sent again when it changes, and an archived chat keeps what it last was |

**On the event stream**, one more line, outside the sequence numbers as `working` is:

| Line | Meaning |
|---|---|
| `{"chats": [{…}, …], "quiet": 1800}` | the chats of the log as it stands, oldest first — after the `log` line, and again whenever one starts, is cut, merged or titled, and when the log lets go of one. It replaces what the app held. `quiet` is the seconds without an item after which a return starts a chat; absent from a server that starts none |

An item belongs to the last chat whose `start` is not above its `order`, and the chat screen
shows the items of the last chat. An app from before chats reads the line as nothing and shows
the whole log, as today. A server from before chats never sends it: the app shows the whole log,
and the button and the tab's list once it has had one.

| Route | |
|---|---|
| `POST /app/chat` | `device`. Starts a chat at the end of that device's user's list: 200 with `{"chat": {…}}`; 409 while a reply is being written. With `"returning": true` it is the app coming on screen and never refused: 200 with the chat in progress — a new, empty one when the last was quiet — or `{"chat": null}` for a list with none |
| `POST /app/send` | `returning` (`true`), from an app that came on screen and has not heard yet: the return's rule is applied before the message is added |
| `POST /app/send` | `chat`, from the page of an earlier chat: that chat's id. The message lands in the chat in progress, and the turn is told which chat it was typed under. Ignored when it names the chat in progress or no chat of the list's |
| `GET /app/chats?device=…&before=<start>&limit=<n>` | `{"chats": […], "more": bool}`: the chats that start before `before`, newest first, and whether there are older ones — the tab's older pages (50 a page, 200 at most). The app asks from the oldest chat the stream gave it, so everything it is handed is archived and may be kept for good |
| `GET /app/chat/<id>?device=…` | `{"chat": {…}, "items": […]}`: the chat and its items, in order — from the archive when archived, from the log before. 404 for an id that is none of that user's |
| `GET /app/search?device=…&q=<words>&before=<order>&limit=<n>` | `{"hits": […], "more": bool}`: what `q` finds in that user's chats, newest first — 30 a page, 100 at most; `before` is the `order` of the last hit of the page before. A hit is `{"chat": {…}, "item": <id> or null, "order", "at", "kind", "snippet"}`: the chat as above, the item found (null: the chat's title answered, `kind` is then `chat` and `order` the chat's `start`), and the stretch of its words around the first hit as spans in order, `{"text": …}` with `"hit": true` on what a word of the question found. A server from before the search answers 404 |

A thumb needs its item in the log (`/app/reaction` answers 410 otherwise, as today), so the app
offers it only in the current chat, not on an earlier chat's page. A reply to a message carries
the text it answers and needs no item: it works from any chat and lands in the current one.

## The steps

Each leaves a working app and server.

### Step 1 — the server: chats by the clock and the button

| File | Change |
|---|---|
| `interfaces/app/Chats.py` (new) | one user's chats: the starts, the clock rule, the block starts, the index and the archive files, the first start's replay. No Quart, no hub, the clock handed in — as `Transcript` |
| `interfaces/app/Transcript.py` | trims whole archived chats and no media; the `chats` line (`set_chats`, sent as `working` is); the items of a range of orders; tells its `Chats` of an item that is new |
| `interfaces/app/AppTransport.py` | a `Chats` per list; says which new item is a block start and when the user wrote; `new_chat(device)`; archives what is due when an item arrives and at start; a leaving user's chats go with their list |
| `interfaces/app/routes.py` | the three routes |
| `assistant/Backups.py` | `cache/app_chats` |
| `assistant/Telemetry.py` | `app_chat` — how each one began |

### Step 2 — the app

In the app's repository (`Keep-Apple`, `Floxy AI/Classes/`).

| File | Change |
|---|---|
| `ChatItem.swift` | `ChatLine.chats`, the `Chat` row |
| `ChatModel.swift` | holds the log's chats, kept on disk with the items; the current chat's items for the screen; trims to the oldest chat of the log instead of 500; `newChat()` |
| `ChatConnection.swift` | the three requests |
| `ChatScreen.swift` | the current chat's items in place of the whole list; the button, off while a reply is on; an earlier chat in the pane — from the model while the log has it, fetched otherwise — with its title and the way back |
| `ChatsTab.swift` (new, out of `MenuScreen.swift`) | the list: the stream's chats, the older pages as the list is scrolled down, kept on disk; a tap shows the chat and, on a phone, closes the menu. The items of an archived chat are fetched when it is opened and held until the app goes |
| `AppModel.swift` | which chat the chat pane shows |

### Step 3 — the idle pass

| File | Change |
|---|---|
| `interfaces/app/ChatSplitter.py` (new) | the blocks as text, the call, the answer checked and handed to `Chats` |
| `interfaces/app/AppTransport.py` | a timer per list, set again by every message of its user's, and at start for a list with a stretch waiting |
| `assistant/Telemetry.py` | `app_chats_pass` — its outcome, the blocks read, the chats made |

### Step 4 — the search (2026-12-09)

| File | Change |
|---|---|
| `interfaces/app/ChatSearch.py` (new) | a question's words, whether a text has them, the snippet |
| `interfaces/app/ChatArchive.py` (new) | the archived chats of a list in `chats.db`, with the index |
| `interfaces/app/Chats.py` | archives into it, takes the old files in, `search` |
| `interfaces/app/Transcript.py`, `AppTransport.py`, `routes.py` | built with `said`; `search`; the route |
| app: `ChatSearch.swift` (new) | the question, asked a moment after the last key, and the hits |
| app: `MenuScreen.swift` | the round search button right of the tabs: on a phone the system's search tab, whose page is the chat list; in the menu's own bar (iPad, Mac) a field in the tabs' place. Since 2026-12-10 the round button right of the tabs starts a new chat, and the search is a magnifying glass on the chat list's first heading: its field takes the tabs' place on every device |
| app: `ChatsTab.swift` | the hits in place of the chats while something is asked |
| app: `ChatScreen.swift`, `AppModel.swift`, `ChatModel.swift` | a hit's chat in the pane, gone to the message, which is marked for a moment |

### Tests

`Chats` over a clock of the test's; the timer's body run by the test, never waited for; the pass
over a scripted LLM, with the answers the code must refuse (a cut off a block start, a button's
cut left out, a title of many lines); a log from before chats; the wire fields pinned as a
contract with the apps.

When built: the `app/` paragraph of `CLAUDE.md` and the wire tables of `APP_CHAT_PLAN.md`.

## To look at with the build in hand

- **Sending from an earlier chat's page.** It lands in the current chat and the screen follows.
  If the jump surprises, that page has no composer. Whether the one line the turn is told is
  enough for a chat the dialog history no longer holds, or the model has to be handed more of it.
- **Thirty minutes and ten.** Both are constants. At thirty minutes what Keep sends on its own
  half an hour after a request — a timer, "tell me when it is done" — opens a chat of its own,
  and only a message of the user's brings the idle pass that may join it back.
- **Messages that leave the screen** on a Mac whose window stayed open over the pass.
- **The swap of the screen** when the clock starts a chat at a message just sent: the message
  stands under the earlier chat for a moment, then alone.
- **What Keep says between a message and the start of its reply** — the answer to a debug
  command, a line said before the turn begins — counts as a block start, so the pass may cut
  there.
- **The pass on a local backend**: a second prompt on a server with one slot costs the chat's
  next reply its cached prefix.

## Later, not planned here

- The answer one came back to. Writing after a long pause opens a new chat, and what Keep said
  before the pause is then a tap away in the tab instead of above the message. Decided
  2026-12-08 to build it so and solve it after: the end of the previous chat shown dimmed above
  a new one, or a pull past the top that brings it in. Since the return (2026-12-09) the chat
  is gone from the screen already when the app opens, and an empty chat names the one before
  it as a first answer: one tap, for reading.
- Renaming and deleting a chat by hand.
- The live log in the database too: a chat would be a range of rows and "archive before trim"
  would go. Left as files on 2026-12-09: memory has to be the truth for an item that streams
  whatever the store, and nothing hurts today.
- What the pictures, videos and command results of years take on disk, and what of an old chat
  may go first.
- An away user's one chat growing without end: it is never archived while it is the last.
- The index as one file: a row per chat, written whole at every change.
