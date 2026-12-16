# The app's Memory tab

Status: built 2026-12-08, server and app. "As built" at the end says where the code left this text.

## Why

The console's Memory group shows what Keep remembers: the memory bank, the procedures, the memos
and the watch list. The app shows none of it. The Memory tab is a fourth tab of the menu
(`APP_MENU_PLAN.md`) with the same four parts, each a card in the Dashboard tab's design: a list
of what the part holds and how large each entry is, and a tap on a row opens its text.

As with the Dashboard's boxes (`APP_MENU_PLAN.md`, step 3), the console has no interface to take
this from: each Memory tab reads the files, masks the vault's values, measures, sorts and draws in
one class. The part that is not drawing moves out first, so the console and the app show the same
rows in the same words.

## What the user sees

- The menu's tabs are **Chat**, **Dashboard**, **Memory**, **Settings**.
- The Memory tab is one scrolling column of four cards, the Dashboard's `Box`: a symbol in the
  card's colour, the title, a line under it, a badge with the part's size.

  | Card | Line under the title | A row |
  |---|---|---|
  | **Memory bank** | when it was last curated, the notes taken since | a section: its dot, name, a bar of its share, its size. The notes since the last curation are a last row of their own, in yellow |
  | **Procedures** | how many, how many unused | a procedure: dot, name, bar, size, when Keep last used it — read or wrote it, whichever came later ("3d") |
  | **Memos** | the same | the same |
  | **Watch list** | the next check, how many are watched | an item, most urgent first: a dot in its state's colour, name, its status ("check due", "on track"), a bar filling towards the next check, the due date |

- A tap on a row opens its text in a sheet over the tab, as a command's result opens over the
  chat: the title, a line of facts, a copy button, a close button, and the text laid out as the
  console lays it out — no markdown marker shown, headings by weight and colour, bullets as dots,
  tables as grids. A watch item's sheet opens with its facts (status, next check with its bar,
  last check, cadence, due, updated, created) over its note.
- A vaulted value is never in the clear: it is masked on the server (`•••• 1234`) and drawn in
  bold orange, as in the console. Nothing in the app reveals one.
- A card shows every row it has, however many: nothing is folded away. The watch list is most
  urgent first, so what needs a look is at its top.
- **The memory is the owner's to read.** On a device of any other user of the app there is no
  Memory tab: its icon is not in the tab bar, and no row and no text reaches that device.
- While the first curation runs, the console's heads-up line stands over the cards.
- A server from before the route: "This Keep server has no memory tab yet. Update it to see one
  here." A server that stops answering leaves the last cards up under a line saying so.

## The colours

The console's, by the names `Palette.swift` already shares with `common/Palette.py`. The app
gains `pink` and `yellowDim`, which it lacks today.

- **Cards**: the four take the first four of the console's document accents in order — the bank
  cyan, the procedures purple, the memos teal, the watch list pink.
- **Rows of the bank, the procedures and the memos**: each row's dot and bar take the next accent
  of `cyan, purple, teal, pink, blue`, as the console's outline does. The sheet opens in the
  colour of the row that was tapped.
- **Watch rows**: the console's states — red a passed due date or a missed check, yellow a check
  that is due, orange an item nobody updated for long, green on schedule, teal a cadence that
  cannot be read, blue one that waits for its date, dim an open one (the last two a hollow dot).
- **Text in the sheet**: bold bright; inline code teal on a plate; a code block
  `mix(label, yellow, 0.45)` on a plate; a link cyan, underlined; a quote in label grey, italic,
  behind a bar; struck text dim; a section's heading in its accent over a rule that fades out; a
  part's heading bright behind an accent bar; a bullet's `Label:` halfway to the accent; a done
  task a green check; the notes band yellow on `yellowDim`; a masked value bold orange.

The Dashboard's rule holds: the server sends no colour. It sends a section's index, a row's
`state` and a span's style, and each screen picks its colour from those.

## Step 1 — the markdown's reading, out of the console

`interfaces/console/widgets/Markdown.py` does two things in one pass: it reads markdown (which
line is a heading, a bullet, a table row; where bold starts; which heading level divides the
document into sections; how large each section is) and it wraps the result to a width as
coloured glyphs. The first half is what the app needs, and `assistant` may not import
`interfaces`.

- **`src/common/MarkdownBlocks.py`** (new): `parse(lines, bands) -> Document(blocks, headings)`.
  A block is one source line's worth: its kind (`heading`, `text`, `bullet`, `numbered`, `quote`,
  `code`, `table`, `rule`, `band`), its source line, its indent, the index of the section it is
  in, and its spans. A span is a stretch of the source line with what its marks made of it:
  `bold`, `italic`, `code`, `struck`, `href`, `key` (a bullet's label). Headings carry what the
  outline needs today: title, level, depth, the line the section ends before, its size. No
  colour, no width.
- **`widgets/Markdown.py`** keeps the wrapping, the inks and `draw_row`. `layout()` becomes
  `parse` then wrap, with the same `Document` of rows and headings as today, so the four tabs
  that use it and `test_markdown_widget.py` do not change. A span keeps its offset in the source
  line, which the inline diff's highlighting needs.

This step changes nothing anybody sees.

## Step 2 — `MemoryView`, and the console onto it

**`src/assistant/MemoryView.py`** (new) is to the memory what `Dashboard.py` is to the dashboard:
what a screen shows of the long-term memory, worked out once for every screen that shows it.

- **Masking is here and nowhere else.** Every text leaves the module through `Redactor.mask`,
  and `masked_spans` marks the masks as spans with `secret` — exact, where the console today
  finds them again on the drawn row and loses one that wraps. A screen cannot forget to mask,
  since it never holds the clear text.
- **The bank**: the curated part and the notes after it (`MemoryFile.curated_length`), the
  figures (characters, words, lines, entries), the sections with their sizes, the last curation
  and the nights on record (the newest `*_memory.md` in `log/memory`), the count of new notes.
- **Procedures and memos**: per file its name, size, `When:` line and last use
  (`MemoryDocs.last_used`) as the words the console's Used column shows, with the count unused
  for 30 days. The heading demotion `ProceduresTab._live_text` does goes with it.
- **The watch list**: `assess`, `Kind`, `Entry` and the wording helpers (`span`, `when`, `days`,
  `day_distance`, `age`) move here from `WatchListTab.py` and `ProceduresTab.py`. A kind becomes
  a `state` (`past_due`, `overdue`, `check_due`, `stale`, `on_track`, `polled`, `waiting`,
  `open`) with its label and rank; its colour and symbol stay the console's.
- **The summary facts**: what the console's summary tiles say (Size, Sections, Last curation,
  New notes; Last used, Unused; Next check, Last check, Watching) as label, value, a `state`
  (`ok`, `idle`, `attention`, `late`) and detail lines.
- **Kept until its source changes.** Reading, masking and parsing a part is redone only when
  its version changes — the bank's file and curation mark, `MemoryDocs.version()`,
  `WatchList.version()`, each with the vault's version. What depends on the clock ("in 2h 5m",
  "3d") is worked out at every asking from what is kept. One lock: the console draws on its
  thread and a route asks from another.
- `snapshot()` is the four cards as JSON; `document(box, id)` is one row's text as blocks.

The console's `MemoryTab`, `BankTab`, `ProceduresTab`, `MemosTab` and `WatchListTab` then take
their text, figures, tiles' words and entries from a `MemoryView` (tests hand them one over a
fake vault, as they hand a redactor today). Scrolling, the outline's drawing, and the bank's
history with its diffs stay in the tabs. `CatalogTab` imports `span` from its new home.

This step changes nothing anybody sees either; the existing `test_memory_tab_*.py` hold it.

## Step 3 — the routes

Both in `interfaces/app/routes.py`, off the event loop, `Cache-Control: no-store`, their fields a
contract with the apps.

**`GET /app/memory`** — `MemoryView.snapshot()`:

| Field | What |
|---|---|
| `notice` | `label`, `text` while the first curation runs, else null |
| `growth` | the memory's size per day, the chart over the cards: `total` ("153 KB"), `ceiling` (the top of the axis, KB), `days` (ISO dates, oldest first, today last) and `layers` — the stack, the base first, each `key` (`bank`, `procedures`, `memos`, `watchlist`), `name` and `sizes` (KB a day, aligned with `days`; null where the part was not recorded) |
| `bank`, `procedures`, `memos`, `watch` | each `size` ("12.3 KB"), `facts`, `rows`, `empty` (what to say with no rows: "No memos saved yet.") |
| a fact | `label`, `value`, `state`, `details` |
| a row of the first three | `id`, `name`, `size` ("1.2k"), `share` (0–1 of the largest), `accent` (the section's index); the bank's notes row has `kind: "notes"`; the procedures and the memos come the last used first — loaded by the assistant or written, whichever came later — and each adds `when`, `used` ("3d", "never"), `idle` |
| a watch row | `id`, `name`, `state`, `status`, `reason`, `next` ("in 2h 5m", "3h late"), `progress` (0–1 of the cadence gone, above 1 when late, null when not polled), `last`, `every`, `due`, `due_state` (`none`, `soon`, `passed`) |

An `id` is a slug: a file's name, `WatchList.slug`, a section's title slugged (a second section
of the same title gets `-2`), `notes` for the notes. What stands above the bank's first section
is a row of its own when it holds more than a title. A part's id is its section's, a dot and
its own title slugged (`the-family.marcus`), and opens as any row's does.

**`GET /app/memory/<box>/<id>`** — `MemoryView.document(box, id)`:

| Field | What |
|---|---|
| `title`, `detail`, `accent` | the sheet's head |
| `facts` | a watch item's, in the console's order; `progress` on the one with the bar |
| `blocks` | the text: each `kind`, `indent`, `section`, `spans`; a heading `level` and `depth`; a bullet `task` (`open`, `done`); a numbered line its `marker`; a table its `rows` of cells and `header`; a band `title` and `detail` |
| a span | `text` and whichever of `bold`, `italic`, `code`, `struck`, `key`, `secret`, `href` apply |
| `text` | the masked markdown, for the copy button |

An id that is no longer there answers 404; the app says the entry is gone and asks for the cards
again.

**The owner's alone.** Both routes take `device`, the id the app names on its event stream, and
answer only when that device is the owner's — `transport.users.of(device) == FIRST_OWNER`, the
check a debug command goes by (`APP_USERS_PLAN.md`). A device linked to another user gets 403
with the line the app shows ("Keep's memory is Marcus's to read."), and `MemoryView` is not asked
at all. A request that names no device is the owner's, as an app from before users is in
everything else. This is routing, as the users are: there are no accounts, and whoever reaches
the address can name the owner's device or none. The refusal is logged with the user it was for.

**No tab to ask from.** The app is told before it asks: the first line of the event stream — the
one that links the device — carries `memory`, the same check's answer (`true` for the owner's
device, `false` for anybody else's). On `false` the app takes the Memory tab out of its tab bar,
on `true` it puts it back, and it keeps the last answer on disk, so the bar is right from launch
and changes only when the name in the settings moves the device to another user. A server from
before the field sends none and the tab stays, with the 403's line in place of the cards.

The app asks for the cards when the tab comes on screen and every ten seconds while it stays
(the menu visible, the tab selected, the app active). A row's text is asked when it is tapped
and is never sent with the cards.

## Step 4 — the app's tab

In `Keep-Apple`, `Floxy AI/Classes/`:

| File | Change |
|---|---|
| `MenuScreen.swift` | `MenuTab.memory` between `dashboard` and `settings` (`brain.fill`, to be checked at the build), its page |
| `Cards.swift` (new) | `Box`, `Badge`, `Meter`, `Dot`, `Hairline`, `Notice` out of `Dashboard.swift`, where they are private; and the asking — route, rhythm, the three troubles — as one generic model both tabs use |
| `Dashboard.swift` | onto `Cards.swift` |
| `Memory.swift` (new) | `MemoryTab`, the decoded cards, the four boxes. The first three share one row view, the Prompt box's grid: dot, name, bar, size, and for a procedure or memo its last use. A card shows all its rows. Both requests carry `device` (`Push.device`); a 403 — a server that refuses and sent no `memory` on the stream — puts the server's line in place of the cards and ends the asking until the tab comes on screen again |
| `MenuScreen.swift`, `AppModel.swift` | The tab bar holds `AppModel.tabs`: every tab, less Memory while the stream's `memory` was last `false` (`AppModel.memoryOffered`, kept in the defaults); a Memory tab that goes while it is up leaves the Chat tab up |
| `Palette.swift` | `pink`, `yellowDim`, the five accents as a list |
| `CLAUDE.md` | the routes and the sources |

## Step 5 — the sheet

- `MemoryDocument.swift` (new): the sheet in the form of `CommandResultView` (head, copy, close;
  half the screen until pulled up on a phone, the system's form sheet on an iPad and a Mac).
  It fetches the row's document when it opens — "Fetching…", gone, failed with a retry, as
  there.
- The blocks are drawn in a lazy column, one styled text per block in the chat's fonts, a table
  as a grid, a code block on a plate that scrolls sideways. The text can be selected. One table
  in the file maps a span's style and a section's index to a `Palette` colour — the only place
  the console's colour rules are restated.
- The chat's `RichText` (the server's HTML dialect for replies) is not touched.

## Tests (server)

- `tests/unit/common/test_markdown_blocks.py`: the reading — sections and their sizes, a label,
  a task, a table with and without its rule row, marks left unclosed.
- `tests/unit/assistant/test_memory_view.py`: the rows and their order per part; the notes row;
  the watch states at fixed moments (the cases of `test_memory_tab_stores.py` that are about
  assessing move here); the kept reading is redone when a file or the vault changes; **no
  vaulted value is in `snapshot()` or in any `document()`**, and each mask is a `secret` span.
- `tests/unit/interfaces/app/test_routes.py`: the fields of both routes, named as a contract
  with the apps; a stale id is 404; an unknown box is 404; a device linked to another user gets
  403 from both routes and nothing of the memory in the answer, a device of the owner's and a
  request without one are served.
- All over the standing cast and a tmp memory folder; no test reads the install's `memory/`.

## Open, to settle before or while building

- **Who parses the markdown.** The plan has the server send blocks. The other way — the server
  sends masked markdown and the app parses it — needs no step 1, but puts the console's reading
  rules in Swift a second time, and leaves the app guessing where a mask is.
- **Sheet or pushed page.** Each menu tab is a navigation stack already, so a row could push its
  text instead. Side by side on a Mac that keeps the text in the 402 pt column; the sheet is
  wider and is what the command result does. Planned: the sheet.

Settled 2026-12-08: the memory is the owner's alone. A long card was first built folded to
eight rows; that was taken out the same day — every row is always shown.

## As built

- **Names on the wire.** A block and a row carry `accent` (the section's index; -1 for the notes),
  not `section`. A card has a `detail` line, worded by the server, beside its `facts`; the app
  draws the detail and the size, and the facts are the console's tiles, there for an app that
  wants them. A procedure's and a memo's row has `used_state` (`today`, `week`, `month`, `idle`,
  `never`) in place of `idle`; a watch row `next_state` beside `next`. A code fence is one block
  with `lines`, a table one with `header` and `rows`. A document has `kind` and, for a watch
  item, `state`.
- **Kept by its text.** A reading is kept until the text it was made from changes (or the vault),
  not by the files' stamps: two writes inside one tick of a file system's clock would have been
  one version. The files are read at every asking, as the console's tabs did every frame; the
  masking and the parsing are what is saved.
- **Every procedure is a section.** `MarkdownBlocks.parse` takes the dividing heading level from
  a caller that knows it (`top`), so a lone procedure with headings of its own is still one
  section under its name — the console's outline used to take its parts for the sections.
- **The console's masks** are still marked on the drawn row (`SecretMarks`); the spans' `secret`
  is what the app draws from.
- **A watch row draws no due date.** The server still sends `due` and `due_state`; the app shows
  the date only in the item's sheet, among its facts.
- **A section's parts** (2026-12-14). A section row of the bank carries `parts`: the headings one
  level under it, the ones the console's outline sets in under a section, each a row of the same
  fields with `kind: "part"`, the section's `accent` and a `share` of the largest section — a
  part's bar reads against its section's. They are nested, not rows of the card's own list, so an
  app from before them shows the sections as it did. A part opens through the same route: its
  text alone, the section's name first in the `detail`. The app sets them in under their section,
  gray and without a dot. The procedures and the memos have none.
- **The growth chart** (2026-12-14). `growth` is the console Dashboard's Long Term Memory chart,
  read by `assistant/MemoryGrowth.py` for both screens: a past day from the header of that
  night's curation log, today from the memory as it stands, the axis's top worked out once. The
  sizes are of the text on disk, unmasked — counts, never text — so today's can differ by a
  sliver from the `size` of the card under it, which is of the masked text. A part the logs
  never recorded has no layer; a server with no bank and no log sends no days. The app draws the
  card over the bank's once there are two days, stacks the layers itself in their cards'
  colours (a null rests on nothing) and says a day's sizes when the day is tapped — a tap and
  not a drag, which on the menu is the way back to the chat. An app from before the field
  ignores it.
- **The app** has one asking model for both tabs (`CardsModel` in `Cards.swift`). A row of a
  procedure or memo is its name, size and last use over its size bar; the `When:` line is sent
  (`when`) and not drawn — the item's sheet opens with it.

## Later, not planned here

- The bank's history: what each curation changed, with the console's diff.
- The whole bank, or every procedure, as one document from a card's title.
- The Vault.
- Search; editing or deleting from the app.
