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

## Step 2 — side by side on the Mac

In a wide window the menu is a column to the left of the chat, both visible, as in Telegram on
the Mac. `Panes` is where that is decided, by its own width and not by the device:

- Wide enough (a threshold near 700 pt): a row — the menu at a fixed width, the chat in the
  rest. No strip, no drag, no menu button, no way-back button.
- Narrower (a Mac window pulled small, a phone): the strip of step 1.
- The settings' first-run rule and the reconnect rule become "the settings tab was left", since
  a menu that is always there never closes.

Open for step 2:

- Whether the iPad gets the row as well in landscape — the width rule would give it.

## Later, not planned here

- What the Chat tab lists, and what the Dashboard shows — the first thing of this plan that needs
  a route on the server.
- A sign on the way-back button that something arrived in the chat while the menu was up.
- A notification tapped while the menu is up bringing the chat forward (the app handles no tap
  today: it comes up as it was left).
- A keyboard shortcut for the menu on the Mac.
