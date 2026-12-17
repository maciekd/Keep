# The app's Photos tab

Status: built 2026-12-17, the server's part and the app's; not yet tried on a phone or against the production library.

## Why

Keep indexes the Photos library with a vision model: every photo has a description, the people on
it, a place and two scores, and all of it can be searched. Only the assistant and the console can
use that today; from the app a photo has to be asked for in words. The Photos tab is a fifth tab of
the menu (`APP_MENU_PLAN.md`) where the library is looked through and searched directly.

## What the user sees

- The menu's tabs are **Chat**, **Photos**, **Dashboard**, **Memory**, **Settings**, and the round
  new-chat button beside them.
- On top a search field. There is no search button: the question is asked 250 ms after the last key,
  as the chats' search does.
- Under it **New / Pretty / Family** as a segmented control, with **Best** before them during a search, and beside that a small menu with the
  range: **Latest week**, **Latest month**, **Latest year**, **All**. The tab opens on Pretty and Latest month.
  A search starts on Best and All; what is chosen during it is the search's own, and emptying the field brings
  back the order and the range from before.
- A grid of square thumbnails, five across, newest first. It loads further as it is scrolled.
- A video has its length in the corner of its tile.
- **The takes of one motif are one tile**, in every order and in a search, with their number in the
  corner (x3). A favorite has a heart in the other corner. Opened, a swipe goes
  through them, the tile's photo first and then the best, and past the last to the next motif. They
  also stand in a strip under the photo, to be tapped. See "Motifs" below.
- A tap opens the photo in the viewer the chat uses (`MediaViewer`): pinch, swipe to the next, drag
  away, save and share. The thumbnail is there at once and the sharp picture replaces it.
- A video opens on its own and is skipped when swiping between photos.
- **Everyone who uses the app sees the photos**, unlike the memory, which is the owner's.
- **The tab is always there.** Where there are no photos to show it says why:

  | State | What the tab shows |
  |---|---|
  | Photos integration off | what it does for you, and on the owner's device **Set it up with Keep**: a new chat with the request in the composer (`AppModel.propose`, as the Dashboard's integrations box). On anybody else's device the text names the owner as the one who can turn it on |
  | a Linux server | Photos needs Keep to run on a Mac |
  | on, nothing indexed yet | Keep is going through the library, and photos appear as it does. When the integration stands still (no key, no credits): that it cannot yet, and to ask Keep why |
  | nothing matches | no photos for this search or range |
  | a server from before the route | this Keep server has no photos tab yet, update it |

Only what Keep has indexed is shown, so a photo just taken appears once it has been described.

## What is there already

- **Search**: `FloxyDatabase.search_photos`, behind the assistant's `search_photos`.
- **Browsing**: `FloxyDatabase.get_photos_paginated`, behind the console's Photos tab: pages, and
  sorts by date, by when it was indexed, and by either score.
- **Thumbnails**: Photos keeps a JPEG of nearly every asset, videos included, at
  `resources/derivatives/masters/<first character of the uuid>/<uuid>_4_5005_c.jpeg`. The short side
  is 360 px, a file around 60 KB. On the production library 99% of the indexed assets have one. A
  tile on a phone is about 78 pt, 234 px at 3x, so nothing has to be resized.
- **The sharp picture**: `PhotoProcessor._get_image_bytes` (1024 px, from iCloud when the original is
  not on disk), and `ICloudPhotoDownloader.download_video_bytes` for a clip. About half the assets
  also have a larger JPEG beside the thumbnail, `derivatives/<character>/<uuid>_1_105_c.jpeg`, with a
  short side of 768 px.

## How a list is made

**The search is the assistant's own**, so both find the same. It matches whole words: a half-typed word
finds nothing. Photos with every word of the question come first, and the tab shows only those where
there are any; the assistant also asks with rows of synonyms, so any one word is still a match. Who is
on a photo counts most, then the place and the short description (`FloxyDatabase.PHOTO_RANK`): over 68
questions for a person and a place on the production library, the photos of somebody or somewhere else
among the first 25 went from 15% to none.

**Best is the match and the looks.** The hundreds of photos of one person in one place all match alike, and the
match alone then put them in the order of how short their descriptions are. So `pretty_score` is added to
the match, which weighs three times as much. Chosen by eye over 13 questions on the production library:
the family score as well was tried and left out, since it put people before the flowers, receipts and signs
that were asked for. A video is measured against the best match among the videos: its short description
otherwise put it first, 29% of the first 25 where 10% of the matches are videos.

| Field | Order | Where the list comes from |
|---|---|---|
| empty | New | `get_motifs_paginated`, `creation_date` |
| empty | Pretty, Family | the same, by the score |
| a question | Best | `search_photos` by `relevance`: the 200 best in the range, best first, as the assistant gets them |
| a question | New | `search_photos` by `relevance`: the 200 best in the range, then newest first |
| a question | Pretty, Family | `search_photos` by `pretty` or `family`: its first 200 in the range, in its order |

- New goes by the date a photo was taken, not when it was indexed: while the old library is being
  worked through, the last indexed ones are years old.
- The 200 are there because one word can match a third of the library. All matches by date would put a
  weak match from yesterday over the photo that was meant.
- An app that asks for `best` without a question gets the newest. A server from before `best` refuses it
  with a 400, and the app then asks for `new`.
- A search is one page. Browsing is paged.
- `get_motifs_paginated` takes the range as `since` and breaks a tie on a score by the newest, as the
  console's `get_photos_paginated` now does, which lists every photo.
- `search_photos` gets no range: it is called with the number of indexed photos as its limit, and the
  range and the 200 are applied to what it returns. Without a range it is asked for 1,000, which
  fold into the 200. On the production index a question of common
  words takes 0.7 s that way, with the database's lock held.
- The ranges are the last 7, 30 and 365 days.

## Motifs

Several pictures are often taken of one thing, and in Pretty and Family they filled the screen: on a
library of 12,000 photos the first 100 by score were about 30 motifs.

- **The server folds, not the app.** The takes of a motif get slightly different scores, and the next
  one is typically 2,000 places further down: the app, which has the pages scrolled so far, could
  neither count them nor fill its pages.
- **Time alone does not do it**: photos less than a minute apart chain up to 222 into one. A photo
  belongs to a motif when it was taken within a minute of its latest take **and** looks like it:
  Apple's Vision makes a print of the library's thumbnail (2 ms, on the Mac, no LLM), and the
  distance to the mean of the motif's prints is at most 0.43 right after the latest take, falling
  to 0.23 at a minute. 12,400 photos become 6,900 tiles, the largest motif 136.
- The numbers (`MotifRule`) were chosen by eye in `tools/photo_motifs_tuner`, a page with a slider
  for each over the owner's own library. It began at 10 minutes and 0.5, and the owner chose a
  stricter one. Who is on a photo was a slider too, and was left at zero.
- `src/integrations/photos/PhotoMotifs.py` does it on a thread of its own, 1,500 photos at a time, the
  newest first: the feed's own fetch waits for the LLM while a library is indexed. The prints are not stored: a break of a minute ends every motif, so a new photo
  only has the photos around it grouped again.
- The table `photo_motifs` holds the result. A photo not in it yet is a motif of its own.
- The tile shows the motif's best photo by the order's score, by `pretty_score` in New, where its
  place is that of its latest take. In a search it is the best match, and the 200 count motifs.
- **A favorite goes before any score**: marked with the heart in Photos, it stands for its motif and
  is first in the strip; of several, the best. The motif keeps its place in the list. In a search
  only a take the search found can stand for it.
- A video is never folded, nor a photo the library has no thumbnail of.

## Step 1 — the contract

`interfaces/app` may not reach the integration by its folder's name, so the photos get a contract
as the cameras have one.

- **`src/assistant/integration/PhotoLibrary.py`** (new): what a photo library implements, and
  `current()`, the one that is on, found through `IntegrationMonitor.of_type`.
  Each answers with a file's path, so a player's byte range never reads a whole clip.
  - `favorites()` — the asset guids marked as a favorite. Nothing of it is stored: `Photos.sqlite`
    answers in 3 ms, so each list asks, and a heart set or taken back is seen at once
  - `thumbnail(photo_id)` — the small JPEG, or None
  - `picture(photo_id)` — the large one, or None
  - `video(photo_id)` — the clip's MP4, or None
- **`PhotosIntegration`** implements it, with the work in `src/integrations/photos/PhotoFiles.py`
  (new):
  - It finds the asset's uuid through its cloud GUID in `Photos.sqlite`, read only, as
    `PhotosCommands` does.
  - An asset with no thumbnail on disk falls back to `picture`, shrunk. One the library no longer
    has is None, and its tile stays a grey square — and so is one hidden or deleted in Photos
    since it was indexed, though its files may still be there.
  - `picture` takes the larger JPEG when there is one and exports only when there is not.
  - An edited photo or clip is exported as edited. iCloud keeps the edit on the `CPLAsset` record and
    the photo as taken on the `CPLMaster`; that one is never handed out for an edited photo. An
    export is named by the edit's time too, so a new edit makes a new one.
  - Exports are kept in a folder under `CACHE_DIR`, the oldest dropped above 500 MB. A video player
    asks for one clip in many byte ranges, and each would otherwise be a download from iCloud. A lock
    per photo makes requests that arrive together wait for one export. One that failed is not
    tried again for two minutes.
  - A clip iCloud has no rendition of is handed out as its original, when that is on the Mac.
  - `//wipe` takes the folder with it, and no backup holds it.

## Step 2 — the view

**`src/assistant/PhotosView.py`** (new), as `MemoryView` is to the memory: the list the table above
describes, and the state of the tab. `state` is `ok`, `off`, `mac_only` or `empty`, worked out from
`IntegrationMonitor` and the count of indexed photos. An integration that is on but has a problem
(iCloud signed out, the indexing out of credits) still shows what is indexed.

The console's tab shows one photo at a time with its details and stays as it is.

## Step 3 — the routes

In `interfaces/app/routes.py`, off the event loop. Their fields are a contract with the apps.

**`GET /app/photos?q=&sort=best|new|pretty|family&range=week|month|year|all&offset=&limit=`**,
`Cache-Control: no-store`:

| Field | What |
|---|---|
| `state` | `ok`, `off`, `mac_only`, `empty` |
| `text` | what the tab says in any state but `ok`, in the server's words |
| `ask` | the question the set-up button puts in the composer. Sent when the state is `off`, and only to a device of the owner's |
| `photos` | the page: `id`, `kind` (`photo`, `video`), `at`, `seconds` (a video's), `caption`, `motif` (the same for all its takes), `alike` (how many it has, 1 for most), `favorite`, `thumb` and `url` (the two routes below) |
| `next` | the offset of the next page, null at the end and for a search |

A page is 100 photos. An unknown `sort` or `range`, or an offset that is no number, is a 400.

**`GET /app/photos/<id>/alike?sort=`**: `photos`, every take of the photo's motif, itself among them,
best first. A 404 for an id the index does not know.

**`GET /app/photos/<id>/thumb`** and **`GET /app/photos/<id>/file`**: the bytes, kept by the app for
a week as the chat's media are. `file` answers byte ranges. An id the index does not know, or bytes
that cannot be had, is a 404.

The routes have no check of who asks, like the chat's media: whoever reaches the server over the LAN
or Tailscale can read the library through them. That is what "everyone" means here, and it is new —
until now a photo left the library only when somebody asked Keep for it.

The log says what was served — how many photos, which order and range, whether a picture came from
disk, the export folder or iCloud — and never the words searched for.

## Step 4 — the app: one tab bar

Five tabs and the new-chat button are more than the system's bar holds on a phone; it puts the rest
under "More". The menu's own bar (`MenuTabBar`), which the iPad and the Mac have already, is used on
the phone too.

- The room works out on paper: 50 pt a tab on a 393 pt wide phone, 47 pt on a 375 pt one with a home
  indicator, where Apple asks for 44. **This is tried in the simulator first**, before the rest of
  the app's part is built on it.
- `MenuScreen.systemBar` and its branch go, with what only it needed: the tab role for the new-chat
  button, `buttonPicks`, `systemBarFoot` and the Chat tab's own copy of the search bar (`fieldUp`).
- To check by hand: the bar stays behind the keyboard while the photos are searched; the chats'
  search field, which takes the bar's place, stands over the keyboard; each page ends above the bar;
  a tab keeps its scroll position; VoiceOver reads the tabs' names.
- Lost with the system's bar: its own press and drag animation.
- Over the photos the bar's glass is darker: their colours drown its icons.

## Step 5 — the app: the tab

- **`PhotoSearch.swift`** (new): the model — the question, the order, the range, the photos, the next
  page. It is `ChatSearch`'s shape: the photos shown stay until the next ones are in, and an answer to
  an older question is dropped. A page drops ids the grid already has: a photo indexed meanwhile
  moves every offset by one.
- **`PhotosTab.swift`** (new): the field, the two controls, a `LazyVGrid` of five columns and the
  states. The menu is a column on an iPad and a Mac, so five is right there too.
- **Thumbnails** get a session of their own with a disk cache of 200 MB, are decoded off the main
  thread and kept decoded in an `NSCache`. A tile that scrolls away cancels its request.
- **The viewer**: a photo is handed over as a `ChatItem` of kind `media`, `thumb` as its `poster`, with
  the grid's loaded photos as its album. `PhotoPage` shows a `poster` until the picture is in, and
  keeps it if the picture cannot be had. `VideoPage` shows the thumbnail under a spinner until the
  clip plays, which may first have to come from iCloud.
- The search field stands in the row of the way back to the chat, so the grid begins higher.
- The viewer asks for the next page near the last photo it has.
- The list is asked for when the tab comes up again when the app returns to it or the
  grid is pulled down, not on a timer. New photos come in over the loaded ones.
- Keep-Apple's `CLAUDE.md` gets the routes.

## Tests (server)

Over the standing cast and an invented library in a temp folder; none reads the machine's Photos.

- `tests/unit/assistant/test_photos_view.py`: each row of the list table; a range with and without a
  question; the 200; ties by the newest; a page's `next`; each state, a server that is no Mac
  included.
- `tests/unit/integrations/photos/test_photo_files.py`: the thumbnail's path from an asset; the
  fallback without one; an asset the library no longer has; two requests at once make one export; the
  folder's limit.
- `tests/unit/integrations/photos/test_photo_motifs.py`: what is one motif and what is not, over
  invented prints; a photo that comes later; a large library in shares; a failure.
- `tests/unit/interfaces/app/test_photo_routes.py`: the fields, named as a contract with the apps; `ask`
  only for the owner; byte ranges; the 400s and the 404s; the words searched for are in no log line.

## Order of work

1. Steps 1 to 3 and their tests. An app from before the tab is not affected.
2. Step 4 in the simulator, then on a phone.
3. Step 5, against the production library over Tailscale: how fast the grid scrolls decides whether
   the thumbnails have to be made smaller.

The server is released before the app.

## Later, not planned here

- Half-typed words in the search, and dates: "harbour 2023" does not find the year.
- Swiping between photos and videos.
- Asking Keep about a photo from the viewer, or sending it to a chat.
- The description, the people and the place in the viewer.
- Pinching the grid to fewer or more across.
