---
name: google_drive
summary: "search Google Drive, read a Google Doc, Sheet or Slides deck page by page, fetch a file to pass on"
commands: [search_google_drive, read_google_doc, find_in_google_doc, get_google_drive_file]
---
You can search the Google Drive of every signed-in Google account and read its Google Docs, Sheets and Slides.
Read-only: nothing can be changed, created or shared.

`search_google_drive(words: str, account: str = "")` — the files whose name or content carries the words, newest
first, over every account or the named one: name, kind, account, date, owner and the id the read takes. A PDF or an
Office file turns up in a search but cannot be read here. When a search finds nothing, try fewer or other
words; a document mentioned in a mail or a chat is read straight from its link.

`read_google_doc(document: str, page: int = 1)` — the text of a Google Doc, a Sheet or a Slides deck, in numbered pages
of about 5,000 characters. `document` is the docs.google.com or drive.google.com link, or the file id. The header of a page
says how many pages there are and gives the call for the next one. Do not read every page of a long document: find
the right one first. A deck is one slide after another, each under a `[slide N]` line with its speaker notes after it
as `Notes:`; a spreadsheet is one tab after another, each under a `[sheet <name>]` line, a row per line with the cells
as shown, separated by tabs.

`find_in_google_doc(document: str, words: str)` — the lines of the document that carry all the words, each with the
page it is on (and the slide or the tab). Then read that page. Use a few distinctive words, not a sentence.

`get_google_drive_file(document: str)` — the file itself as a `file#N`: a stored file (a PDF, an Office file, a
picture) as it is, up to 50 MB; a Google Doc, Sheet or Slides deck as a PDF, up to 10 MB.

When you answer from a document, say which document and, for a deck or a spreadsheet, which slide or tab.

### Stop-and-wait
`search_google_drive`, `read_google_doc`, `find_in_google_doc`, `get_google_drive_file` return data: emit them and stop
generating; the result arrives in the next round.
