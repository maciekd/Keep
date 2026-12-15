# The app's menu

## Why

The app is one screen: the chat, with voice mode over it and the settings in a sheet. There is no
place for anything else — a list of chats, the house at a glance. The menu is that place: a
second screen to the left of the chat with tabs along its bottom, the way Telegram's chat list
stands behind a chat.

Step 1 is the shell, built to be tried in the hand: the way in and out, the tabs, and the
settings moved into one of them. The two other tabs are blank. Step 2 puts the menu and the chat
side by side on the Mac. Neither step touches the server.

All paths below are in the app's repository (`Keep-Apple`, `Floxy AI/Classes/`).

## What the user sees

- The chat's top bar has one button, top left: the menu (a drawn glyph, `MenuButton`: two lines, the lower one shorter). The gear is gone.
  The connection line ("Reconnecting…") stands beside the button instead of where it is now.
- The button, or a drag to the right anywhere on the chat, brings the menu in from the left. The
  chat leaves to the right, all of it — nothing of it stays on screen. The two move as one strip
  and follow the finger; let go, and the strip settles on whichever side the movement was headed
  for.
- The menu has three tabs along its bottom, in the system's tab bar: **Chat**, **Dashboard**,
  **Settings**. Chat and Dashboard are a title over an empty page. Settings is the panel that is
  a sheet today, without its Done button.
- Back to the chat: a button top right of every tab (`chevron.right`), or a drag to the left.
- The menu opens on the tab it was last left on; the first time, on Chat.
- An app without a server opens in the menu, on Settings — where the sheet comes up today. So
  does a message sent, and a voice mode asked for, without one.
- Voice mode opened while the menu is up (the Action button) closes the menu under it, as it
  closes the settings sheet today: what is said lands in the chat.

## Step 1 — the shell

Built 2026-12-08. Seen in the simulator: the first run in the menu on Settings, the chat with its
menu button. Not yet tried by anyone: the drag, and the buttons' slide — the simulator takes no
touches from a script.

### The two panes

`RootView` holds the chat and the menu in a new container, `Panes`, under the voice screen:

- Both panes are there for the app's life and each is laid out as the whole screen; only their
  `offset` moves (the chat by `progress × width`, the menu by `(progress − 1) × width`). The
  chat keeps its scroll position, its draft and its connection — it is what `RootView` already
  does with the voice screen. A `NavigationStack` with the chat pushed would build the chat anew
  at every return, and an `HStack` twice the screen's width would hand both panes the wrong safe
  areas, which the composer reads to find the keyboard.
- The pane that is off screen takes no touches and is hidden from accessibility.
- Each pane's place is a modifier that alone reads how far in the menu is, so a finger moving
  the strip never runs the chat's body — nor builds a `ChatScreen`, whose model reads the kept
  chat from disk.
- `AppModel` gets `menuOpen`, `menuTab` (`MenuTab`: `chat`, `dashboard`, `settings`),
  `openMenu(_ tab:)`, `closeMenu()`; `settingsOpen` goes, and its three writers call
  `openMenu(.settings)`. `openVoice` closes the menu where it sets `settingsOpen = false` today.
- Opening and closing each resign the keyboard — the composer's on the way in, a settings field's
  on the way out — as the movement begins, not as it ends.
- Every opening and closing is logged, with the tab.

### The drag

A `UIPanGestureRecognizer` on the app's root view (`MenuDrag`, installed by `RootController`),
not a SwiftUI `DragGesture`: over a scroll view that one either loses to the scroll or takes it
away.

- It begins only for a pan that is more sideways than up or down, and only in the direction that
  leads somewhere: rightwards on the chat, leftwards on the menu. Everything else stays the
  list's — every scroll view's own pan waits for this one to fail, which it does the moment it
  would begin.
- A finger's alone: a pointer dragged sideways on an iPad selects text.
- A pan that starts in a view scrolling sideways is that view's — in the chat that is the
  picture tray over the composer.
- Released, the strip goes where the finger's speed was taking it (the projected end past half
  the width), on a spring that starts at that speed.
- The Mac has no drag in step 1: the buttons alone.

### The menu

`MenuScreen` is a `TabView(selection:)` over `AppModel.menuTab` on a phone. On an iPad and a Mac
the system puts a tab view's bar at the top, as words without icons, and the Mac's stands in the
window's title bar — over the chat as well. There the three pages are kept in a stack with one
shown, under a bar of the menu's own (`MenuTabBar`) made in the likeness of the phone's. Each tab is a `NavigationStack`
with its title and the way back as a trailing toolbar button — one shared modifier, so a new tab
states its content and nothing else. `ChatsTab` and `DashboardTab` are empty.

### The settings as a tab

`SettingsView` loses `dismiss`, the Done button and `onClose`. Three things hung on the sheet's
coming and going and need a new moment:

- **Applying a change.** Today the sheet's dismissal reconnects the chat. A menu is closed far
  more often than the settings were, and `ChatModel.connect()` restarts the stream each time, so
  the chat reconnects on the menu's closing only when the server or the name is no longer what
  it connected with. The "settings left" line is logged when the tab goes off screen.
- **Checking the server and the notifications.** Today each opening of the sheet asks `/health`
  and reads the notification permission. A tab is built once, so both are asked again whenever
  the tab comes on screen (the menu open and the tab selected), beside the checks it has.
- **First run.** `ChatScreen.onAppear` opens the menu on Settings, without animation.

### Files

| File | Change |
|---|---|
| `Panes.swift` (new) | the container, the strip's offset, the pan (`MenuDrag`) |
| `SceneDelegate.swift` | `RootController` installs the pan; no picture paste into the menu |
| `MenuScreen.swift` (new) | the tab view, `MenuTab`, the two empty tabs, the page modifier |
| `RootView.swift` | `Panes` in place of the bare `ChatScreen` |
| `AppModel.swift` | the menu's state in place of `settingsOpen` |
| `ChatScreen.swift` | the top bar; no sheet; reconnect on the menu's closing |
| `SettingsView.swift` | a tab's page; checks when shown |
| `CLAUDE.md` | the sources section |

The project's groups follow the folder, so a new file needs no entry in the project file.

### To look at with the build in hand

None of this can be settled without seeing it:

- **Strip or parallax.** Telegram's list moves a third as far as the chat, which slides over it.
  The plan is the plain strip; the parallax is one factor on the menu's offset.
- **The way back, top right.** It mirrors the way in. If the thumb expects it where the menu
  button was, it moves top left.
- **The drag against the chat's own touches**: selecting text, the long press on a message, the
  picture tray, a table in a reply.
- **Keyboard focus on the Mac and the iPad**: Tab must not land in the pane that is off screen.

## Step 2 — side by side on the Mac and the iPad

Built 2026-12-08. Seen on an 11-inch iPad simulator in portrait: the menu a column on Settings,
the chat beside it. Not yet seen on a Mac, nor a window resized across the line.

In a wide window the menu is a column to the left of the chat, both visible, as in Telegram on
the Mac. `Panes` decides it by its own width and not by the device (`Panes.sideBySideFrom`,
740 pt — the column and a chat of some 340 pt), so an iPad, the mini included, has the row in both orientations and the strip in a narrow split, and a Mac
window pulled small has the strip:

- Wide: the menu a column of an iPhone's width (`Panes.menuWidth`, 402 pt) with a hairline on
  its right, the chat in the rest. One width: a column the user resized was tried and dropped.
  No strip drag, no menu button, no way-back button.
- The menu's own tab bar is icons alone, halfway between its tabs' own width and the composer's across the column, as tall as the chat's composer (50 pt), of its glass and at its height
  from the bottom (`ChatScreen.composerLift`), so the two stand level side by side.
- The two ways are one layout whose values change (`Pane`), so crossing the line never builds the
  chat anew. Either way the chat is on screen after a crossing.
- `AppModel.sideBySide` holds it; `openMenu(tab)` then only picks the tab — the first run lands on
  Settings beside the chat — and `closeMenu` does nothing.
- The settings' checks and the chat's reconnect follow `AppModel.settingsShown` (the menu visible
  and on Settings) instead of the menu's closing, which side by side never comes. Since the
  settings may stay on screen while a message is written, a send reconnects first when the server
  or the name is no longer what the stream was opened with.

## Step 3 — the Dashboard's boxes

Built 2026-12-08. The app builds for the simulator and the three boxes were seen as a rendered
picture over sample rows. Not yet seen: the tab in the app against a running server.

The Dashboard tab shows three boxes of the console's Dashboard: **Feeds**, **Integrations** and
**Prompt**. The console had no interface to take them from — each tab read the system's
singletons and drew cells in one step — so the part that is not drawing moved out first:

- `src/assistant/Dashboard.py` builds each box as plain values: the rows, their order, their
  words ("1 234 / 23 356 photos ETA: 13h", "needs 2FA", "12.3 KB") and their counts. No colour,
  symbol or width: a screen chooses those from a row's `state`.
- The console's Dashboard tab draws its three tiles from those boxes, and the Catalog tab takes
  its status words from the same table, so the app and the console cannot say different things.
- `GET /app/dashboard` returns `Dashboard.snapshot()`:

  | Box | Fields | Row |
  |---|---|---|
  | `machine` | `name` (the chip, or the system's name where none is known), `detail`, `rows` | `name` ("CPU", "GPU", "GPU memory", "CPU temp"), `value`, `share` (0–1 of its bar), `state` (`ok`; a temperature is `warm` from 75°C and `hot` from 95°C) |
  | `feeds` | `rows`, `total` | `name`, `state` (a `FeedState`), `paused`, `progress` (0–1, null while catching up without a count), `count`, `detail` |
  | `integrations` | `rows` (enabled first, by name), `ok`, `enabled` | `name`, `state` (an `IntegrationState`), `status`, `attention`, `description` (what it is, in a few words), `ask` (what the owner asks Keep about it — the text of the chat a tap on the row starts; empty for a row with nothing to ask) |
  | `prompt` | `rows`, `total`, `over_budget` | `name`, `bytes`, `size`, `share` (of the largest row), `age`, `recent` |
  | `plan` | `name` (empty on no subscription), `rows`, `note` | `name` ("5 h", "Week"), `value`, `share` (0–1 of the window used), `resets`, `state` (`ok`, `warm` from where background work gives way, `hot` when full) |
  | `cost` | `name` (empty on a subscription and without an admin key), `total` (30 days), `yesterday`, `ceiling` (the top of the axis, dollars), `days` (ISO dates in UTC, today last), `rows`, `note` | `name` (the API key's), `total`, `amounts` (dollars a day, aligned with `days`) |

  The fields are a contract with the apps. There is no push: the app asks every two seconds
  while the tab is on screen (the menu visible, the tab selected, the app active) and not
  otherwise. The route is as open as the chat's — whoever reaches the address may read it.
- In the app (`Dashboard.swift`): `DashboardModel` asks and decodes, `DashboardTab` lays the
  boxes out as cards in one column. A server that does not answer leaves the last boxes up
  under a line saying so; one from before the route (404) is told to be updated.

The **machine** box came after the three (2026-12-08) and stands on top: the chip and what it has
("Apple M4 Max", "32-core GPU · 14-core CPU · 36GB Unified Memory") over a bar each for the CPU,
the GPU and the GPU's memory — what the GPU has in use as a share of the machine's memory, which
a Mac's GPU shares with the CPU (the console's chart draws it against what the GPU has allocated). `common/Machine.py` reads it at every asking: one `ioreg` call on a Mac,
and the CPU's load over the time since the asking before (the first answer after a pause is the
average over the pause). A server with no GPU to read — Linux — goes by its system's name and
shows the CPU alone. The last row is the CPU's temperature where it can be read: a Mac with
`macmon` installed. A reading takes that tool a second, so `Machine.Thermometer` answers with the
last one and reads the next on a thread of its own — the row is missing from the first answer
after a pause and there two seconds later; without the tool there is no row. Its zones and its
scale (110°C) are `Dashboard.py`'s, which the console's temperature chart draws by as well. The console's header line is drawn from the same words; its GPU monitor
reads through the same module. An app treats the box as optional, so it still reads a server
from before it. Seen in the simulator over a stand-in server handing out a Mac's real readings;
not yet against a running Keep.

**A row of the integrations starts a chat** (2026-12-14): an install is as useful as the
integrations it has on, and the ones that are off used to open into dim names and no more.
A row now carries `description` and `ask`, and the count of the integrations that are off opens
into one a line, with what each is and "Set up". A tap on a row with an `ask` — one that is
off, not configured or waiting for a sign-in — starts a new chat with that text in the composer,
to be sent or changed. The words are `Dashboard.ASKS`, so the wording changes without an app
release, and the app's whole rule is "a row with `ask` is tappable": one that needs macOS on a
Linux server has none. Only on the owner's device (the stream's `memory` line, as the Memory tab):
setting an integration up ends in questions only the owner answers. A server from before the two
fields leaves the app with the names it had. Built on both sides; not yet seen in the app
against a running server.

A box added later goes the same way: into `Dashboard.py` first, the console's tile onto it,
then a field of the snapshot. The Dashboard's charts are the hard ones — their samplers belong
to the console's tab and run only while it shows.

## Later, not planned here

- What the Chat tab lists: `APP_CHATS_PLAN.md`.
- The Dashboard's other boxes: the last request's timing, the resources, the charts.
- Whether the Dashboard is the owner's alone, as a debug command is.
- A sign on the way-back button that something arrived in the chat while the menu was up.
- A notification tapped while the menu is up bringing the chat forward (the app handles no tap
  today: it comes up as it was left).
- A keyboard shortcut for the menu on the Mac.

**What the model costs** (2026-12-15) is the tab's last box, as it is the console's: the plan's
limits on a subscription (`plan`, which the server already sent) or a column a day of what each
API key spent (`cost`). The bill was the console tab's own, read by a monitor that wrote into the
tab; it is now `common/AnthropicCost.py`, which keeps one reading for whoever asks and fetches
again in the background after five minutes. The admin key and the request stay on the server;
the apps get names and amounts, and the route is as open as the rest of the dashboard. Seen in
the simulator over a stand-in server with invented figures; not yet against a running Keep.
