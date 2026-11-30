<p align="center"><img src="docs/images/banner.svg" width="100%" alt="Keep — personal AI done right"></p>
<br>
<p align="center">
Self-hosted digital assistant
</p>
<br>

<table>
<tr>
<td align="center">
<img src="docs/images/video.gif" width="300" alt="A chat with Keep"><br>
</td>
</tr>
<tr>
<td>
<br>
<p align="center">
<a href="https://github.com/maciekd/Keep/actions/workflows/linux.yml"><img src="https://github.com/maciekd/Keep/actions/workflows/linux.yml/badge.svg?branch=master" alt="Linux tests"></a>
<a href="https://github.com/maciekd/Keep/actions/workflows/mac.yml"><img src="https://github.com/maciekd/Keep/actions/workflows/mac.yml/badge.svg?branch=master" alt="Mac tests"></a>
<a href="LICENSE"><img src="https://img.shields.io/github/license/maciekd/Keep?color=blue&label=License" alt="License: AGPL-3.0"></a>
</p>

### Keep
Keep is your personal <b>digital assistant</b>. 

It has analyzed your messages and every photo you’ve taken and has excellent long-term memory: it remembers all the names, all the places, all the plans and everything you need to do, without you explaining anything.

Talks to you by chat, terminal and voice, and integrates with your life: shopping, appointments, cameras, the lot.

<b>Refined over two years of daily use in real homes.</b>

<img src="docs/images/banner.svg" align="left" width="2000" height="0" alt="">
</td>
</tr>
</table>

<table>
<tr></tr>
<tr>
<td>

### Claude…
Keep can run on an <b>Opus + Fable hybrid</b>. Keep stores everything on your machine but thinks on Anthropic’s servers. Passwords and card numbers go in the Keep Vault, encrypted on your machine: the model never sees them. Read the [privacy section](#privacy) before you install.

Estimated Anthropic API <b>cost</b> is $80-200 / month. On a Claude Max, Ultra or Team plan you get <b>$100–500 of free</b> API credits.

### …or 100% local AI
**[Keep is highly optimized for local AI](docs/local-ai.md)**: on a Mac with Apple Silicon and 32 GB of memory the installer sets everything up for you.

<img src="docs/images/banner.svg" align="left" width="2000" height="0" alt="">
</td>
</tr>
</table>

<br>

## Try it out!
You can have Keep running in minutes:
```bash
curl -fsSL https://raw.githubusercontent.com/maciekd/Keep/release/install.sh | bash
```

<table>
<tr></tr>
<tr>
<td>

### Safety
Keep has <b>no shell access</b>, only dedicated toolkits for what it needs (home, mail, calendar and so on). Sensitive commands, such as sending an email, need <b>your approval</b> first. Safe by design, not by promise.

### Requirements
<b>4 GB RAM</b> and a <b>Mac or Linux</b> (Ubuntu/Debian). A Mac that listens through its own microphones needs <b>16 GB</b>. Local AI needs at least <b>32 GB</b>.

If you have your life in iCloud a Mac signed in to your personal iCloud is recommended. This can be the server machine or a separate satellite machine. 

Everything else — email, smart home, cameras, cars — is optional, and Keep walks you through setting it up.

<img src="docs/images/banner.svg" align="left" width="2000" height="0" alt="">
</td>
</tr>
</table>

<br>

## Interfaces

<table>
<tr><td width="190">⌨️&nbsp;<b>Terminal&nbsp;UI</b></td><td><img src="docs/images/banner.svg" align="left" width="2000" height="0" alt="">Text chat in a Claude Code-style terminal UI.</td></tr>
<tr><td><img src="docs/images/telegram.svg" width="18" height="18" alt="" valign="middle">&nbsp;<b>Telegram</b></td><td>The same chat on your phone, with images and voice messages.</td></tr>
<tr><td>💬&nbsp;<b>iMessage</b></td><td>Keep as a contact of its own: give it an Apple ID and the family texts it like a friend, alone or in a group chat.</td></tr>
<tr><td>🎙️&nbsp;<b>Voice</b></td><td>Keep hears, thinks and answers in its own voice, fast enough to feel like a real conversation.</td></tr>

</table>

<br>

## Features

Keep is a state-of-the-art digital assistant that shops, finds any photo you ever took, watches the house and fixes its own bugs: **[see what it did in a year in a real home](docs/features.md)**.

<br>

## Integrations

Every integration is off until you turn it on, and Keep walks you through the setup of each one.

<table>
<tr><td width="190">🍎&nbsp;<b>Apple</b></td><td><img src="docs/images/banner.svg" align="left" width="2000" height="0" alt="">iCloud Find My for the family's phones, Photos, iMessage, Reminders, and iCloud mail and calendars</td></tr>
<tr><td>✉️&nbsp;<b>Email</b></td><td>Any IMAP mailbox plus Gmail and Microsoft 365, many accounts side by side; Keep reads 2FA codes itself</td></tr>
<tr><td>📅&nbsp;<b>Calendars</b></td><td>CalDAV (iCloud, Fastmail, Nextcloud), Google and Microsoft 365 in one week view; Keep adds, moves and deletes events</td></tr>
<tr><td>🏠&nbsp;<b>Home</b></td><td>Home Assistant, Indigo, Philips Hue, Plejd and HomeKit (via HomeClaw) for lights, switches, locks, sensors, thermostats, covers and scenes</td></tr>
<tr><td>📹&nbsp;<b>Cameras</b></td><td>Arlo, Ring and UniFi Protect</td></tr>
<tr><td>🚗&nbsp;<b>Cars</b></td><td>Tesla, Volvo, Hyundai, Kia and Genesis; the whole family's cars as one fleet</td></tr>
<tr><td>♨️&nbsp;<b>Heating</b></td><td>Heat pumps through a Husdata gateway: readings and setpoints</td></tr>
<tr><td>🏊&nbsp;<b>Pool</b></td><td>Aseko pool units, through aseko.cloud</td></tr>
<tr><td>🎵&nbsp;<b>Music</b></td><td>Sonos, HEOS (Denon, Marantz) and Spotify</td></tr>
<tr><td>📁&nbsp;<b>Files</b></td><td>Dropbox and Google Drive, searched and read; Keep follows the edits of your Google Docs</td></tr>
<tr><td>🌦️&nbsp;<b>Weather</b></td><td>YR forecasts and rain radar</td></tr>
<tr><td>⛴️&nbsp;<b>Ferries</b></td><td>Trafikverket car ferry departures</td></tr>
<tr><td>🌐&nbsp;<b>Web</b></td><td>Search, page reading, a real headless browser for sites that need clicking, and X</td></tr>
<tr><td>💬&nbsp;<b>Chat</b></td><td>Telegram and WhatsApp; Keep follows the family's group chats and can send on your behalf</td></tr>
<tr><td>🎙️&nbsp;<b>Voice</b></td><td>Fusion of local Whisper transcription and ElevenLabs, for <i>low latency</i> combined with <i>high accuracy</i></td></tr>
<tr><td>🛠️&nbsp;<b>Self&nbsp;Improvement</b></td><td>Keep reads its own logs and code through Claude Code, finds bugs and sends you the pull request</td></tr>
</table>

> [!TIP]
> Missing something? Ask Keep to write the integration itself: it analyses the code, builds it and opens the pull request for you (or me) to review.

<br>

## Architecture

<p align="center"><a href="https://keep-ai.dev/atlas/"><img src="docs/images/atlas.png" width="70%" alt="The Keep Atlas"></a></p>

Curious how it fits together? The **[Keep Atlas](https://keep-ai.dev/atlas/)** is a zoomable map of the whole server: every package, module and class with a one-line description, and a walk through one spoken request from the microphone to the speaker.

<br>

## Privacy

Let's be honest: an assistant that reads your mail, sees your photos and messages is a privacy minefield. Here is where Keep stands today.

When running [100% local AI](docs/local-ai.md) everything stays on your private machine (but see the note about telemetry below).

When running on Claude:

- 💾 **Your data lives on your Mac.** The database, photo index, logs and voice profiles never leave it, and there is no Keep cloud.
- ☁️ **The thinking happens on Anthropic's servers.** Anthropic does not train on API data by default; but you need to be ok with this.
- 🔐 **Secrets stay out of it.** The Keep Vault keeps passwords, card numbers and the like encrypted on your Mac, and the AI only ever sees placeholders. It is a system for hiding secrets from the cloud, not for anonymizing everything you say.

> [!IMPORTANT]
> **Telemetry.** Keep sends usage events to the cloud: a random install id, whether the install succeeded (or the step it failed in), the Keep version, which interface and integrations are in use, the names of the commands a turn ran — never their arguments, prompt size, etc. For the first 7 days after install the events also carry your queries and Keep's replies, so we can see where the first steps trip people up; after that they never do. Vault secrets are placeholders in the transcript. Turn it all off with `telemetry.enabled: false` in `config.yaml`. To have your data deleted, send us the `telemetry.id` from your `config.yaml`.
<br>

## License

Keep is free software under the [GNU Affero General Public License v3.0](https://github.com/maciekd/Keep/blob/master/LICENSE). You may run, study, change and
share it; if you distribute a modified Keep, or let others use one over a network, you must share your changes
under the same license. Copyright © 2024–2026 Maciek Drejak.
