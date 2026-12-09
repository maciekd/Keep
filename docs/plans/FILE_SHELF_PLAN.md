# The file shelf: a file the assistant met can be passed on

All seven steps are built. The tables below say what was built where it differs from what was
planned; "Not verified yet" is what no test of the unit suite can show.

## Why

"Take the screenshot from that mail and put it on a Linear issue" cannot be done, and neither can
"forward the invoice to the accountant" or "send Charlotte the picture from the front door". The
reason is the same every time: a command that meets a file describes it and drops the bytes, and
no command takes a file.

| Where a file turns up today | What is left of it |
|---|---|
| a mail attachment (`MailAccount._process_attachments`) | the analyzer's description or the PDF's text |
| a picture, document or video sent in a chat | seen for that turn; the history keeps a note |
| `browse_screenshot` | the last one only, in memory, for `send_screenshot` |
| `fetch_camera_images` | image blocks for one round |
| a picture or video in a WhatsApp, iMessage or Telegram feed message | the description |
| a PDF at a URL, a Dropbox or Drive file | its text |
| an image in a Linear issue | the Markdown link, which nobody follows |

The shelf is the one thing between them: every file in transit is kept for a week under a
short id, each result names the ids of the files it carried, and a command that can take a file
takes the id.

## The shelf

`assistant/FileShelf.py`, over `cache/shelf/`. It imports nothing but `common`.

- **The id** is `file#N`: a counter that only rises and is never reused. Not the filename: names
  collide (`image.png`), most files have none (a still, a screenshot), and a mail's sender
  chooses the name — it is never something the model types back as an argument. `file#` collides
  with no id there is (`PE-AB`, `photo#42` is Photos' own, `F-`/`P-`/`H-`/`Q-`/`S-` are music).
- **On disk** `cache/shelf/<N>-<safe name>` and `index.json` (the counter and, per file: name,
  type, size, origin, when put, content hash). Owner-only, the index written whole and renamed.
- **`put(data, name="", mime_type="", origin="") -> ShelfFile | None`**. The same bytes put again
  give the id they have and start their clock again, so a mail read twice names the same ids.
  None for a file over `FILE_MAX_BYTES` or a full disk: the caller names the file without an id.
  Shelving must never cost a command its result.
- **`get(ref) -> ShelfFile | None`** takes `file#7` or `7`. **`refs(text)`** finds the ids in a
  text, **`is_refs(text)`** says whether a text is nothing but ids (the shape of a files
  argument), and **`resolve(argument)`** is what every command that takes files calls: the files,
  or the sentence to answer with. `ShelfFile.label()` is the one wording of a file:
  `file#7: invoice.pdf (PDF, 212 KB)`, the name with whatever could end a bracket or a line taken
  out; `described()` is the same without the id, for a person.
- **`origin`** is a few words for a person — "the mail PE-AB from alice@example.com", "the Front
  Door camera" — shown on the approval card and in `//files`.
- **Kept** 7 days, 5 GB in all (the oldest go first), 50 MB a file. Cleaned at every `put` and at
  start; `get` checks the age itself, so there is no timer. An id that is gone answers "file#7 is
  no longer kept (files are kept 7 days)". A week, because a picture sent in a chat cannot be
  fetched again the way a mail, a Dropbox file or an issue can.
- **A ref a source resolves on demand**: `register_source(prefix, fetch)` lets an integration
  answer for ids of its own (`photo#42`) — `get` asks it, puts the bytes and hands back the
  file. Photos is the one user (`PhotoShelfSource`, registered while the integration is on); the
  library is never copied, and a photo exported in the last ten minutes is handed back from the
  shelf, since one request resolves its files more than once.
- `//wipe` removes the folder; no backup holds it (it is in transit). `//files` lists it.

## What the model is told

Each source words its file with `label()` in the text it already writes, so the id is in the
history as long as the row is. Two core commands, in `res/prompt.md`, since ids turn up in
results of every toolkit and in the user's own messages:

`view_file(files: str)` — the file itself for the model: a picture as an image block (the vision
size), a PDF's or a text file's text, a video's description. Any other type answers that it has
no reader and can still be sent. Stop-and-wait (`Toolkits.LOADS`).

`send_file(files: str, caption: str = "")` — sends it to the chat being answered (the owner's
chats from a check). Replaces `send_screenshot`, whose profile gate it keeps: refused where the
user has no screen. Several pictures go as an album, each a JPEG of at most 2048 px. Not
stop-and-wait: silent when the chat took the file.

It stands beside `post_message` as a reply stands beside a post: the file goes back to whoever
asked, by the request's own route, and the model names no destination. `post_message` cannot
stand in for it — a request from a guest's chat, from voice or over HTTP has no destination of
its own, and `owner` is the route of a push: every owner chat and an alert, not the chat that
asked.

`files` is one or more ids separated by spaces, everywhere a command takes files.

## Where a file is put on the shelf

| Source | Where in the code | What is shelved | How the id shows |
|---|---|---|---|
| Mail | `MailAccount._process_attachments` | every attachment that is not junk, the unreadable types (Word, Excel, zip) included | `--- Attachment file#7: invoice.pdf (PDF, 212 KB) ---` over the text or description, `[attachment file#8: … not read: type …]` for an unreadable type — the label stands where the MIME type and the sender's size stood |
| Mail, inline images | same; `_is_junk_media` | an inline image of `INLINE_MIN_BYTES` (50 KB) or more — a pasted screenshot; an inline video stays junk | `[inline image file#9: … , not described]`: a newsletter's banners cost no vision call, `view_file` shows one that matters |
| Chat, photos | `RequestProcessor._build_image_blocks` | each photo of the request (every chat, the app's form, `/stream`); a picture sent as a file is the JPEG the transport made of it | `_photo_note` names the labels instead of the `log/images` paths |
| Chat, documents and videos | `ChatSession._prepare`, `MediaIntake.shelved_label` | the file as it was downloaded; a video only once it was described, an undelivered document never (no bytes) | `[User sent a document, file#7: …]`, `[User sent a video, file#8: …]` |
| Browser | `WebAccess` `browse_screenshot` | the PNG as captured; `_last_screenshot_bytes` and `log/screenshots` are gone | `Screenshot of <url> — <label>.` |
| Cameras | `Commands._fetch_all_camera_images` | each image block, as `<camera>.jpg` — the providers are untouched | `Camera: Front Door — file#7: …` |
| PDF at a URL | `WebAccess._fetch_pdf_content`, the PDF branch of `browse_open` | the PDF, one without a text layer included; bytes that do not start as a PDF (an error page) never | a line over its text |
| Feeds | the three `describe`/`analyze` points (`WhatsAppIntegration._describe_media`, `IMessageIntegration._analyze_media_attachment`, `TelegramFeedIntegration._analyze_media`) | the picture or video that was downloaded to be described, one whose description failed included | `<description> [file#N: …]` in the row's media text |
| Dropbox | new `get_dropbox_file(path)` | the file at the path, any type, under the read's own size cap; a Paper doc as its Markdown export | the command's result is the label |
| Google Drive | new `get_google_drive_file(document)` | a stored file through `alt=media`; a Doc, Sheet, Slides deck or Drawing exported as PDF (Google's export stops at 10 MB) | the same |
| Linear | `LinearIntegration.issue` | the images of the description and of the comments shown, eight fetches a read (`LinearFiles.shelved`); one that starts past the display cap is not fetched | the link is rewritten to `![alt](file#N)` before the text is capped |
| Photos | `register_source("photo", …)` | a photo or video when a command is handed `photo#42` | `search_photos` lists bare numbers, so the Photos toolkit names the `photo#N` form |

A feed row outlives its file: its id then answers "no longer kept". A row stored without a
description (`analyze` off, a video over the analyzer's cap) downloads nothing and has no id.

The Dropbox and Drive commands are separate from the reads: a read serves text from its cache
without downloading, and they must work for an image or a spreadsheet, which have no text.

Linear's images are fetched only from Linear's own upload host (`uploads.linear.app`,
`LinearClient.is_asset`) — the API key goes to no address an issue's text names.

Every `fetch_camera_images` shelves fresh stills: new bytes each time, so nothing is shared
between two fetches.

## Where a file can go

| Sink | Change |
|---|---|
| The chat being answered | `send_file`, above |
| The model | `view_file`, above |
| `send_email` | `send_email(to, subject, body, account = "", files = "")`: `MailAccount.send` builds a multipart message when there are files. `MailAccount.FILES_MAX_BYTES` — 20 MB in all — refused with the sizes otherwise; a Microsoft account (Graph) carries 3 MB, its attachments riding inside the one `sendMail` request |
| `post_message` | `post_message(destination, text, files = "")`: the text is the caption of the first file and may be empty then; one over 1024 characters goes ahead as a message. `Destinations.send_files` hands each file to `Destination.send_file`: the hub's `owner`, a Telegram group, a user of the app (pictures and videos, as its list shows them). A destination without it (a room, an iMessage chat) refuses the post whole; a file the chat did not take is named in the failure |
| Linear | no new parameter: in a new issue's description or a comment `![alt](file#7)` stands where the picture goes and `[name](file#7)` links any other file. `create` and `comment` check the ids before any call, upload each file (`fileUpload`, then a PUT to the signed address) and put the asset's address in its place — the notation `read_linear_issue` shows. `update_linear_issue` has no text field, so it takes none |

A files argument is taken from the tail of the arguments by its shape (`FileShelf.is_refs`),
before the under-quoted text of a body is put back together — as `send_email` finds its account
(`Commands._mail_arguments`: the two in either order, an empty argument in front of them
skipped). A body that is an id and nothing else stays the body: only what stands after the
third argument is looked at.

Left out on purpose: `report_issue` (a public repository), the outgoing messengers
(`send_imessage`, `send_whatsapp`, `send_telegram`), a browser upload, an upload to Dropbox or
Drive, files in memos (they need to outlive the shelf).

## The chats

One optional method on the contract, so no transport has to change:

`ChatTransport.send_file(conversation, data, name, mime_type, caption="") -> bool` — the default
sends a picture through `send_photo` and a video through `send_video`, and answers False for
anything else.

- **Telegram** overrides it for the other types: `bot.send_document`, the caption cut as a
  photo's is.
- **Console** overrides it: a `[file, name, size]` line in the pane (`ChatPane.add_media`).
- **App** inherits the default: pictures and videos as today, no other file. **iMessage**
  carries nothing, as today.

`Notifier.send_file` / `ChatHub.send_file` fan out as `send_photo` does (`_fan_out`: back to the
asking chat, or as a message Keep sends on its own). `Destination` gets an optional `send_file`:
the hub's `owner`, the Telegram groups and the app's users set it. When no chat took the file the command says so
(`MEDIA_NOT_DELIVERED`), naming a chat that cannot show that type.

## Approval

`send_email` is approved on a card that shows its arguments
(`CommandProcessor._gate_sensitive_command`). An id says nothing to the owner, so the card shows
each file's `described()` and origin in its place, on a line of its own — "invoice.pdf (PDF,
212 KB), from the mail PE-AB from alice@example.com". A file an outsider sent is about to leave
again; the card is where the owner sees that. This is `Commands.approval_details`, which reads
any sensitive command's arguments: one that is nothing but ids of kept files is shown as the
files, and a card without such an argument is what it always was.

A mail that cannot go is never put on a card: `Commands.refusal` asks the command's owner for a
`refuse_<name>` hook before the owner is asked, and `refuse_send_email` answers for a file that
is not kept and for files heavier than the sending account carries.

`post_message` and the Linear commands run without a card today and keep doing so with a file.
A file is not vault-redacted as a text is: a screenshot of a page that shows a secret shows it.
That is `send_screenshot`'s behaviour today, now with more places to go.

## Prompt texts

Short, per the rule: what the model cannot know.

- `res/prompt.md`: a file a result or a message carried is named `file#N` and kept 7 days; the
  two commands; `files` on `post_message`.
- `res/toolkits/email.md`: `files` on `send_email`, and the sentence on attachments says what a
  read mail comes with.
- `res/toolkits/browser.md`: `send_screenshot` goes; `browse_screenshot` no longer names a path.
- `src/integrations/linear/toolkit.md`: one sentence on the `(file#N)` notation.
- Dropbox and Drive toolkits: the new command each. Photos: the `photo#N` form.

`testsuite_prompt.md` is still to be rebuilt where the private tree is linked in (`res/prompt.md`
changed); nothing in the private suites calls `send_screenshot`.

## Steps

Each step ships on its own.

1. **The shelf, the two commands, the chats.** `FileShelf`, `view_file`, `send_file`,
   `ChatTransport.send_file` with Telegram and the console, `Notifier.send_file`, `//files`, the
   wipe. Screenshots are the first source, and `send_screenshot` is removed.
2. **The core's sources.** Mail attachments with the inline rule, chat uploads, camera stills,
   PDFs at a URL.
3. **Linear.** The upload and the notation in the three writing commands; the images of an
   issue read. With step 2 this is the case that started it: a mail's image on an issue.
4. **Mail and messages out.** `send_email` with files and the approval card; `post_message`
   with files and `Destination.send_file`.
5. **The feeds.** WhatsApp, iMessage, Telegram.
6. **Dropbox and Drive.** `get_dropbox_file`, `get_google_drive_file`.
7. **Photos.** `photo#N` wherever a file is taken.

Tests go with each step, over the cast's data: the shelf's own (ids never reused, the same bytes
one id, expiry with a faked clock, the size caps, a restart keeping the index), each source
naming an id that `get` answers with the same bytes, each sink over a fake (the MIME parts of a
mail, the two Linear calls, a transport that refuses a type). The unit conftest moves the shelf
to a tmp folder.

## Not verified yet

Built from documentation and over fakes; none of this was run against the real service.

- **Linear.** The argument types of `fileUpload` (from a community SDK's source, not Linear's
  schema reference). Whether `uploads.linear.app` takes the personal key bare, as the client
  sends it to GraphQL — the one documented example is `Bearer <token>` — and whether that host
  redirects to signed storage (the code then relies on `requests` dropping the `Authorization`
  header when the redirect leaves the host). The size Linear refuses a file at: none is
  documented, so only the shelf's 50 MB applies. How Linear shows `[name](asset address)` for a
  file that is no picture.
- **Drive.** That an export over 10 MB answers 403 `exportSizeLimitExceeded` (another reason
  still comes back as Google's own message, without the "10 MB"), that `alt=media` and the PDF
  export answer with `Accept: */*`, and that a Drawing exports as PDF. Confirmed from the
  documentation: `drive.readonly` covers both calls.
- **Microsoft (Graph).** That `sendMail` takes `fileAttachment` entries up to the 3 MB
  `GraphMailAccount.FILES_MAX_BYTES` allows — the 4 MB request limit is from memory of Graph's
  documentation. A larger file would need a draft and an upload session.
- **Telegram.** The bot's `send_document` (mocks only), and the name and type Telethon gives a
  feed's file (`msg.file.name`, `msg.file.mime_type`).
- **WhatsApp** gives a file a type and never a name: its files are `photo.jpg` / `video.mp4`.
- **How much lands on the shelf.** A busy group's videos or a check that fetches the cameras
  often could push a morning's invoice out under the 5 GB cap. If the log shows that, feed and
  camera files get a cap of their own.

Settled: **the call formats.** `qwen`, `qwen4`, `dsml` and `invoke` order named parameters by
the declaration (`NamedParameterFormat._positional`) and hand a declared one that was left out in
front of a given one over as an empty string — `files` without `account` arrives fifth behind an
empty fourth, `files` without `text` third behind an empty second. Taking the files by shape and
skipping the empty argument covers it; `test_files_out.py` holds each format to it.
