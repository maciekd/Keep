# chatgif — scripted chat animations for the README

A conversation with the assistant as a YAML script, turned into the README's animation. Nothing here
talks to the real assistant, so it is reproducible, private and easy to redo after a copy tweak.

```
docs/chatgif/
  serve.py           plays a scenario to the real Keep app, for a screen recording of it
  convert.py         the recordings → the README's animated WebP
  render.py          the older renderer: a Telegram-looking chat drawn in headless Chrome → GIF
  player.html        the chat UI render.py draws
  scenarios/*.yaml   one file per conversation, read by both
  assets/            avatars and photos the scenarios use
  out/               rendered output (gitignored)
```

## Recording the real app

```bash
source .venv/bin/activate
python docs/chatgif/serve.py docs/chatgif/scenarios/chair.yaml      # port 8877; --port for another
```

`serve.py` is a server the Keep app takes for a real one: the chat routes and every item are the real
server's (`src/interfaces/app`), and the script stands where the assistant would. It reads no install —
the example config, a chat in a temporary folder, no phone registered for notifications.

1. In the app's settings, set the server to one of the addresses the terminal prints (the simulator:
   `localhost:8877`). The chat comes up empty.
2. Start the screen recording, then type what the terminal says next. Whatever is sent is answered by
   the scenario's next reply — the thinking, the commands, the photo, the text streaming in — and a
   `transition` empties the chat for the next conversation.
3. Stop the recording and set the app's server back.

A message with a picture needs that picture on the phone first (AirDrop it from `assets/`; for the
simulator, `xcrun simctl addmedia booted docs/chatgif/assets/shampoo.jpg`). In the app, `//restart`
empties the chat and starts the script over, `//restart 3` at the third conversation; the stop button
plays the rest of a reply at once. Turn on a Focus while recording: the phone is still registered with
the real server, whose notifications would land in the take.

## From the recording to the README

Cut the recording into the clips to show, then:

```bash
brew install ffmpeg webp                         # once
python docs/chatgif/convert.py part1.mp4 part2.mp4 part3.mp4 --out docs/images/app_interface.webp
```

The clips play one after another as one animated WebP: an `<img>` like a GIF, so it plays by itself
(a video in a README waits for a click), in full colour and at a fraction of a GIF's size. An iPhone
records its screen in HDR, which `convert.py` brings to sRGB — read as it is, the recording is grey.

`--width` (600: the README shows the image 300 px wide, so this is 2×), `--fps` (20) and `--quality`
(75) trade size for looks: 69 s come to 10 MB as they are, 8 MB at `--fps 15` or `--width 480`, 6 MB
with both. `--gif` writes a GIF beside it, for where a WebP is not shown.

With an `.mp4` after `--out` the same clips become one H.264 video (720 px, 30 fps, 4 MB for the 69 s).
GitHub plays a video in a README only from its own attachment store: drag the file into the text box
of an issue or a comment on github.com and use the `https://github.com/user-attachments/assets/…`
address it puts there — a video in the repository itself is shown as a link.

## The drawn chat (`render.py`)

### Setup (once)

```bash
source .venv/bin/activate
pip install -r docs/chatgif/requirements.txt     # Playwright drives the Google Chrome already on the Mac
brew install ffmpeg                              # if missing
```

### Render

```bash
source .venv/bin/activate
python docs/chatgif/render.py docs/chatgif/scenarios/chair.yaml                 # → docs/chatgif/out/chair.gif
python docs/chatgif/render.py docs/chatgif/scenarios/chair.yaml --mp4 --out docs/images/chair.gif
python docs/chatgif/render.py docs/chatgif/scenarios/chair.yaml --preview       # live player in the browser, no GIF
```

The scenario's `width` / `height` set the frame; the chair scenario is phone-proportioned (540×960) so it
reads well on GitHub mobile. `--width` rescales the output without changing the layout.

`--preview` is the fast way to iterate on a script: the page loops in real time and reloading picks up
the YAML on the next `render.py --preview`.

## Writing a scenario

Copy `scenarios/chair.yaml`. Every message is `from: user` or `from: assistant` with `text`, `time`
and optionally `image` (a path relative to the scenario file). A user message is typed into the compose
bar and sent; an assistant message shows `typing…` in the header, then streams in word by word.
Timing knobs (`cps`, `thinking`, `pause_before`, `after`, and the global `lead` / `tail` / `transition`) are
documented at the top of that file, as is `snap_scroll` (keep it on: a gliding scroll re-encodes any
photo in view on every frame and can make the GIF ten times larger). A bare `- transition` item between messages ends one conversation and
starts the next on a blank chat. An assistant message's `commands` list is the "• doing X" echoes it
posts while working, one per `command_pace` seconds before the reply; its `thought` is the thinking the
app shows meanwhile (`serve.py` only). Text supports `**bold**`, `*italic*`, `~~strike~~` and `` `code` ``.

Drop new avatars or photos into `assets/`. Keep the content fictional or your own: the GIF ends up on
the public landing page.
