<p align="center"><img src="docs/images/keep-symbol.png" width="680" alt="Keep"></p>
<p align="center">
Your personal digital assistant
</p>
<br>
<table>
<tr>
<td>
<br>
<p align="center">
<a href="https://github.com/maciekd/Keep/actions/workflows/linux.yml"><img src="https://github.com/maciekd/Keep/actions/workflows/linux.yml/badge.svg?branch=master" alt="Linux tests"></a>
<a href="https://github.com/maciekd/Keep/actions/workflows/mac.yml"><img src="https://github.com/maciekd/Keep/actions/workflows/mac.yml/badge.svg?branch=master" alt="Mac tests"></a>
<a href="LICENSE"><img src="https://img.shields.io/github/license/maciekd/Keep?color=blue&label=License" alt="License: AGPL-3.0"></a>
</p>

<h3 align="center">Keep</h3>

<b>Refined over two years of daily use in real homes:</b>
* The family's flight was delayed. Keep told them about EU261, filed the claim minutes after landing and chased the airline for months until it was granted: €1,600 back.
* The fridge technician came while the family was in Italy. Keep unlocked the door and watched the cameras until the van left.   
* Keep failed to warn that the cushions were out before rain. It traced the miss to a changed forecast API, rewrote its own code and shipped the fix.

Keep learns from your messages and photos and has excellent long-term memory: it remembers all the names, the places, the plans and everything you need to do, without you explaining anything.

Talks to you through the Keep app, terminal and voice.

You own it. Keep runs on your Mac or Linux machine, on a [local model](https://keep-ai.dev/go/local-ai/) if you like, and its memory is plain Markdown files on your disk.

[Safe](#safety) by design.

<img src="docs/images/keep-symbol.png" align="left" width="2000" height="0" alt="">
</td>
</tr>
</table>

## Try it out!
You can have Keep running in minutes:
```bash
curl -fsSL https://raw.githubusercontent.com/maciekd/Keep/release/install.sh | bash
```
📱 On your phone? [Send the install link to your computer](https://keep-ai.dev/go/remind/)

The installer asks which AI you want to use.

**Just curious?** Nothing is connected at the start: no mail, no messages, no smart home. Keep will offer to set them up. <b>Say "not now" and just chat</b>.

[Manual installation](https://keep-ai.dev/go/manual-install/) shows what the installer does, step by step.
<br>
<br>

## Interfaces

### Voice
Keep hears, thinks and answers in its own voice, fast enough to feel like a real conversation. This can be done through local mics on the server or the Keep app:

<p align="center">
<a href="https://keep-ai.dev/go/voice/"><img src="docs/images/voice_interface.webp" width="300" alt="Play the video: a conversation with Keep in voice mode"></a>
</p>

### Keep app
The best way to talk to Keep: chat, voice and notifications on your iPhone, iPad and Mac.

<!-- The same recording with sound: docs/images/app_interface.mp4, uploaded as
https://github.com/user-attachments/assets/5abcfb86-b5aa-4512-8502-f6df98ee4fca
(GitHub's player on the web only: the GitHub app shows the bare link). -->

<p align="center">
<img src="docs/images/app_interface.webp" width="300" alt="A chat with Keep"><br><br>
<a href="https://keep-ai.dev/go/app/"><img src="docs/images/app-store-badge.svg" height="48" alt="Download on the App Store"></a><br>
<sub>Currently available over TestFlight</sub>
</p>

### Terminal
Text chat in a Claude Code-style terminal UI.

<p align="center">
<img src="docs/images/terminal_interface.webp" width="100%" alt="A chat with Keep in the terminal">
</p>

### Telegram
The same chat in a [Telegram bot](https://keep-ai.dev/go/telegram/), with images and voice messages.

### iMessage
Keep as a contact of its own: give it an Apple ID and the family texts it like a friend, alone or in a group chat.

### WhatsApp
Keep reads your WhatsApp chats and groups and sends messages for you, after your approval.

<br>

## Select your AI

The installer asks what you have and sets Keep up on it. 

Keep stores everything on your machine; with a cloud model it thinks on that vendor's servers. Passwords and card numbers go in the Keep Vault, encrypted on your machine: the model never sees them. Read the [privacy section](#privacy) before you install.
<br>
| You have | Keep runs on | Good to know |
|---|---|---|
| **Claude Max, Ultra or Team** | Our <b>Opus + Fable</b> hybrid | Using Anthropic API, the plan's <b>$100–500 of free</b> monthly credits pay for it. Recommended. |
| **Claude Pro** | <b>Opus</b>, on your existing plan | Using Claude Code under the hood. Keep shares the limits with your own use of Claude |
| **ChatGPT Plus, Pro or Business** | <b>Astra 6.3</b>, on your existing plan | Using a ChatGPT sign-in. Keep shares the limits with your own use of ChatGPT |
| **A Mac with Apple Silicon and 32+ GB** | [100% local AI](https://keep-ai.dev/go/local-ai/) | The installer sets everything up for you |

### What it costs

- **On Claude Pro or a ChatGPT plan: nothing extra.**<br>Keep uses your plan's limits and shows them clearly in the terminal and the Keep app. Background work pauses at 80% of a limit, so there's room left to chat. At 100%, Keep tells you which limit and when it resets, then waits. It never goes on to Claude's paid extra usage unless you type `allow` for it.
- **On Claude Max, Ultra or Team: you get $100–500 of free API credits a month.**<br>Claim them at claude.ai → Settings → Billing → API credits. Keep stops when your credits run out, unless you have turned on auto-reload.

<br>

## Safety
Safe by design, not by promise:

- 🧰 **No shell**<br>Keep can only run its own named commands (home, mail, calendar and so on). There is no terminal for it to reach.
- ✋ **You approve what leaves the house**<br>Sending an email or a message in your name, opening the garage, changing the heating: these wait for your yes. Reading, searching and looking things up never do, so Keep stays useful. 
- 🔐 **It never sees your secrets**<br>Passwords and card numbers live in the Keep Vault, encrypted on your machine, and the AI works with placeholders.
- 🪝 **Prompt injection protection**<br>Keep catches the obvious prompt injection attacks automatically. For the ones that slip through, sensitive commands still need your approval, and guests in your chats can't run any commands at all.

<br>

## Requirements
<b>4 GB RAM</b> and a <b>Mac or Linux</b> (Ubuntu/Debian). A Mac that listens through its own microphones needs <b>16 GB</b>. Local AI needs at least <b>32 GB</b>.

If you have your life in iCloud a Mac signed in to your personal iCloud is recommended. This can be the server machine or a separate satellite machine. 

Everything else — email, smart home, cameras, cars — is optional, and Keep walks you through setting it up.

<br>

## Features

Keep is a state-of-the-art digital assistant that shops, finds any photo you ever took, watches the house and fixes its own bugs. [Some examples of what Keep did in a real home](https://keep-ai.dev/go/features/).

<br>

## Integrations

Keep comes with loads of integrations, ranging from [Teslas, door cameras and the family's WhatsApp groups to heat pumps, pool chemistry and the local car ferry](https://keep-ai.dev/integrations/). Missing an integration? Have Keep write it itself through the self-improvement system.

<br>

## Architecture

<p align="center"><a href="https://keep-ai.dev/atlas/"><img src="docs/images/atlas.png" width="70%" alt="The Keep Atlas"></a></p>

Curious how it fits together? The [Keep Atlas](https://keep-ai.dev/atlas/) is a zoomable map of the whole server: every package, module and class with a one-line description, and a walk through one spoken request from the microphone to the speaker.

<br>

## Privacy

Let's be honest: an assistant that reads your mail, sees your photos and messages is a privacy minefield. Here is where Keep stands today.

When running [100% local AI](https://keep-ai.dev/go/local-ai/) everything stays on your private machine (but see the note about telemetry below).

When running on Claude:

- 💾 **Your data lives on your machine.** The database, photo index, logs and voice profiles never leave it, and there is no Keep cloud.
- ☁️ **The thinking happens on Anthropic's servers.** Anthropic does not train on API data by default; but you need to be ok with this.
- 🔐 **Secrets stay out of it.** The Keep Vault keeps passwords, card numbers and the like encrypted on your machine, and the AI only ever sees placeholders. It is a system for hiding secrets from the cloud, not for anonymizing everything you say.

> [!IMPORTANT]
> **Telemetry.** Keep sends usage events to the cloud: a random install id, whether the install succeeded (or the step it failed in), the Keep version, which interface and integrations are in use, the names of the commands a turn ran — never their arguments, prompt size, etc. For the first 7 days after install the events also carry your queries and Keep's replies, so we can see where the first steps trip people up; after that they never do. Vault secrets are placeholders in the transcript. Turn it all off with `telemetry.enabled: false` in `config.yaml`. To have your data deleted, send us the `telemetry.id` from your `config.yaml`.

<br>

## License

Keep is free software under the [GNU Affero General Public License v3.0](https://github.com/maciekd/Keep/blob/master/LICENSE). You may run, study, change and
share it; if you distribute a modified Keep, or let others use one over a network, you must share your changes
under the same license. Copyright © 2024–2026 Maciek Drejak.
