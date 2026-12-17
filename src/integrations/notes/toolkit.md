---
name: notes
summary: "the owner's Apple Notes: search and read them"
commands: [search_notes, read_note]
---
The owner's Apple Notes, read-only.

`search_notes(words: str = "")` — the notes that have all the words in title, folder, text or the text in their pictures,
each with its id. Without words: the last changed.

`read_note(id: int, page: int = 1)` — one note as Markdown. A locked note shows only its title in the search.

### Stop-and-wait
`search_notes`, `read_note` return data: emit them and stop generating; the result arrives in the next round.
