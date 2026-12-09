# App users: a conversation per person in the app

Status, 2026-12-03: phases 1 and 2 are built — the server, and the app's side in `Keep-Apple`
— and covered by the unit tests. Not yet run with two real phones, and no TestFlight build has
gone out with it.

## Why

The app's chat is one list for every phone (`APP_CHAT_PLAN.md`, "one conversation for every
phone"). In a household of two that is one person reading the other's questions and answers.
After this plan each person has their own list in the app, on all of their devices, and one of
them is the owner: where approvals, secrets and the messages Keep sends on its own go.

There are still no accounts. A person is the name typed into the app's settings, as today; that
is temporary and stays. What the plan adds is the place a real identity later plugs into: a
user list with ids on the server, and devices that belong to a user.

## Decided

- **A user is a record on the server**, found by the name the app sends. Created the first time
  a name is seen.
- **Only the app's list is per user.** The assistant's dialog history and memory stay one, as
  for the console, Telegram and iMessage: in Charlotte's chat it knows what Marcus asked.
- **One owner for now**: whoever `owner_name` names, the one place that says it. Approvals,
  secrets and Keep's own messages go to the owner's chat. More owners come with real users
  (Later) — a second config key beside `owner_name` would be two places saying who owns the house.
- **Everybody else is a full household member**: every command runs for them. Not a guest.
- **Notifications follow the user**: a push goes to that user's devices.
- **The assistant can write to a user**: each is a `post_message` destination by name.
- **Debug commands (`//wipe` …) are the owner's** in the app.
- **The reactivation clock is left alone**: any household member's turn resets it.
- **Today's transcript is the owner's.**
- **A different name is a different user.** No rename and no merge yet. While the name is the
  identity, a rename and a device handed to somebody else look the same to the server, and with
  two devices of one person a guess flips back and forth. With ids in place both are small
  explicit operations later.

## The model

```
user ──< device          a device belongs to the user whose stream it last opened
  │
  └── conversation ── transcript
```

**The owner is built in.** It is whoever `owner_name` names, read live from the config,
and it needs no record. A request with no name, or with that name, is theirs. Its conversation
is `app` and its transcript `cache/app_chat.json` — both exactly as today, so nothing is
migrated and a server that goes back to an older release finds its chat where it left it.

**Every other user** is a record: an id (random), the name as first typed, when it was made.
Names match trimmed and without case. Their conversation is `app:<id>`, their transcript
`cache/app_chat_users/<id>.json`. The media folder stays one for all (`cache/app_chat_media/`:
the ids are unguessable, and a transcript only ever deletes the files its own items name).

Being the owner is routing, not security: until identity is real, whoever reaches the address
can type the owner's name — the same trust as today. `imessage_chat.owners` and Telegram's
`allowed_chat_ids` are another matter and stay as they are: they say which phone number or chat
id may speak as an owner there.

**A device** is linked to a user when it opens its event stream, and at no other time. Every
other call follows the link. A device with no link is the owner's. A stream that names no
device links nothing and makes nobody, whatever name it carries.

Limits: 16 users. A user who never wrote and has no linked device is dropped at start (a typo
leaves nothing behind); over the limit the one unused longest leaves with its transcript.

A list made for a new name opens with one line saying whose it is. The owner whose name in the
app is not spelled as `owner_name` has it would otherwise land in an empty chat without a word,
with the approvals and Keep's own messages going to a list no device of theirs shows.

## Writing to a user

The assistant learns who can be reached from the `{DESTINATIONS}` line of its prompt, which
follows the registry in `assistant/Destinations.py`. The app transport adds one destination per
user under the user's name, labelled as the Keep app — the owner included once there is
somebody beside them: a household of one keeps `owner` alone, and its prompt does not change.
`post_message("Charlotte", …)` puts a notice in her list and pushes it to her devices, whatever
`notify_channel` says — that key is about what Keep sends unasked. A post to the list the turn
came from is that turn's reply (`serves`), as for iMessage.

- A user is registered when it is created and released when it is dropped.
- The bare name is the app's: the iMessage chat registers a person as `Charlotte-imessage`,
  always, so "Charlotte" means the same list whichever interface started first. The name is
  still claimed, not taken (`Destinations.claim`): where something else answers to it (a
  Telegram group of that title), the app's is `Charlotte-app`.
- `owner` stays what it is: the owner's lists, announced by the chat that alerts.

## The wire

Additions to `APP_CHAT_PLAN.md`; nothing is removed or renamed.

| Call | New | Meaning |
|---|---|---|
| `GET /app/events` | `device`, `user` | who is listening: resolves the user, links the device, opens that user's list |
| the `{"log": …}` line | `user` | whose list this is, by the server's spelling of the name |
| the `{"log": …}` line | `memory` | whether the memory is this device's to read — the owner's alone; the app shows no Memory tab on `false` (`APP_MEMORY_PLAN.md`) |
| `POST /app/send` | — (`device` and `user` are there) | goes to the conversation the device is linked to |
| `POST /app/stop` | `device` | stops the reply of that device's conversation |
| `POST /app/approval`, `/app/secret` | — | the token finds the prompt, in whichever list it stands |
| `POST /app/device`, `GET /app/media/…` | — | unchanged |

Each transcript has its own `log` id. An app that changes its name reconnects with the cursor
of the old list, is answered `{"reset": true}` and the whole new list — the path a restarted
server already takes.

**Old apps keep working.** An app that does not name its device on the stream is never linked,
so all of it — the list, its messages, its pushes — is the owner's, with the name as a
label on each message. That is today's behaviour, unchanged. A new app against an old server
sends two parameters the server ignores. The two sides can be released in either order.

## The server

`src/interfaces/app/`:

- **`Users.py`** (new) — the users and the device links, in `cache/app_users.json`: `resolve(name)`,
  `link(device, user)`, `of(device)`, the limits. No hub and no Quart.
- **`Transcript.py`** — takes its file and the media folder as arguments; `drop()` for a user
  that leaves (its file and the media its items name, never the folder).
- **`AppTransport.py`** — a transcript per conversation, opened when first needed. Every method
  already takes `conversation` and ignores it; each now writes to that conversation's list. The
  turn bookkeeping (whose reply is in flight, which phone asked) becomes per conversation.
  - `owner_conversations()` — the owner's conversation alone.
  - `attended()` / `alerts()` — the owner's list has a listener / the owner has a phone registered.
  - `alert`, the reply's end and the questions push to the devices of that conversation's user.
  - `asked_elsewhere` — a line in the asker's own list saying the question is with the owner.
  - a destination per user (above), and a debug command typed in a list that is not the owner's
    is answered with a line saying so and never reaches the session.
- **`routes.py`** — the parameters above.
- **`Devices.py`, `Push.py`** — unchanged. Whose a device is, is the link's to say.

`ChatHub` needs no change: it already keeps a session per conversation, asks an approval in the
owner conversations when the turn came from another one, and tells that chat.

Outside the package: `Backups.py` (the wipe list gains `app_users.json` and
`app_chat_users/`), the `interfaces/app` and Destinations paragraphs of `CLAUDE.md`, and
`APP_CHAT_PLAN.md` (its "Decided" and its wire tables). No config key is added.

## The app (`Keep-Apple`)

- `ChatConnection`: `device` and `user` on the event stream, `device` on stop.
- Settings: the line under "Your name" says what the name now decides — which chat this device
  shows; empty is the owner's. The stream already reconnects when the settings close.
- Not built: the chat's top bar showing whose list it is, from the `user` of the `log` line.
- Nothing else: the copy on disk is whichever list was shown last, and the server's reset
  replaces it. Push registration and the notification extension do not change.

## What does not change, and will be felt

- **One request at a time.** A new message from anybody ends a reply in flight for anybody
  (`Assistant.stream`) — as a console message ends a Telegram reply today. With separate lists
  the person whose reply stopped no longer sees why.
- **Voice** from the app (`/stream`) is in no list, as today.
- **The reactivation clock** (`Reactivation.owner_spoke`) is reset by any household member's
  turn: the messages are for a household gone quiet.

## Phases

1. **The server.** `Users`, a transcript per conversation, the routes, the owner's routing,
   the destinations. Old apps notice nothing.
2. **The app.** The parameters and the settings line; a TestFlight build.
3. **Later, each on its own.**
   - Rename and merge a user, remove one — by the owner asking Keep, or in the console.
   - A token per device, handed out by pairing: the link stops being a claim. The model above
     stays; `Users` becomes the household's people list in the core, shared with voice id and
     the iMessage and Telegram lists.
   - More than one owner: a flag on the user's record, given by an owner asking Keep (an
     approval in the owner's chat), not a second config key. Every owner then gets every
     question and unasked message, and the first answer wins. With it, one people list for
     every chat: an iMessage or Telegram entry names its person and takes its role from there.
   - Saying in a list why its reply stopped when another user's message superseded it — or
     queueing instead.

## Tests

`tests/unit/interfaces/app/`, with the standing cast (Marcus the owner, Charlotte, Frances):

- `Users`: a name resolves without case; no name is the owner; an unlinked device is the
  owner's; the link moves with the stream's name; the limits; an unreadable file.
- The transport over a real `ChatSession`: two users' turns end in their own lists and nothing
  crosses; a household member's command that needs an approval shows the prompt in the owner's
  list and the waiting line in the asker's; a message Keep sends on its own is in the owner's
  list and in no other; each push goes to the devices of its conversation's user; a debug
  command runs from the owner's list and not from another.
- The destinations: one per user under its name, gone with the user; a post lands in that
  user's list alone and is pushed to that user's devices; a name iMessage holds is not taken.
- The routes: the stream with and without `device`; a name change answers a reset. The new
  parameters are a contract with the apps — pinned, and named so.
- An old app (no `device` on the stream, a name on its messages) behaves as before this plan.
