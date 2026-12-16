# Keep on 100% local AI

Keep can do all its thinking on a model running on your own hardware, so all private information stays on your machine. 

On a Mac powerful enough, the installer asks where Keep should think and sets the local model up itself: choose **I want local AI, set up for me**. On any other machine, or for a model or server of your own, start on Claude and ask Keep to move you to local AI, or choose **Custom setup** and write it into `config.yaml` yourself. Do that first, before you connect anything, and nothing sensitive leaves your machine.

One line of `config.yaml`, `local_backend`, is the switch between the two.

## What the installer sets up

On a Mac with Apple Silicon, 32 GB of memory and 30 GB of free disk, the installer:

- installs [oMLX](https://github.com/jundot/omlx) through Homebrew and starts it at login
- downloads Qwen 3.8 27B
- points Keep at it, with no Anthropic key

If the setup fails, the install goes on with Claude instead.

## Supported setups
| Model | Server | Local Backend | Memory | Set up by |
|---|---|---|---|---|
| **DeepSeek V4.1 Flash 1214**, with vision. Recommended if your Mac can carry it | [oMLX](https://github.com/jundot/omlx) | `openai` | 256 GB | [you, in four steps](#recommended-deepseek-v41-flash-1214-on-omlx) |
| Qwen 3.8 27B, with vision | [oMLX](https://github.com/jundot/omlx) | `openai` | 32 GB | the installer |

Both are tested with Keep. DeepSeek V4.1 Flash 1017 on DwarfStar, what we recommended before, is [at the end of this page](#reference-deepseek-on-dwarfstar).

Ollama (`ollama`) and any OpenAI-compatible server such as llama.cpp (`openai`) work too. The model server can run on Keep's server machine or elsewhere on your network.

## Recommended: DeepSeek V4.1 Flash 1214 on oMLX

This is what we run Keep on ourselves, and it works exceptionally well: an M5 Ultra with 256 GB of memory, oMLX 0.8.6rc2 and [DeepSeek-V4.1-Flash-1214-oQ2.5h-mtp](https://huggingface.co/Jundot/DeepSeek-V4.1-Flash-1214-oQ2.5h-mtp), a 2.5-bit build. It writes about 60 tokens a second there, and the next turn of a chat starts in about half a second.

The model takes 342 GB of disk and about 212 GB of memory, up to 224 GB on long prompts: oMLX reads its Engram tables, 123 GB, from the SSD. Leave disk space for oMLX's prompt cache as well.

1. **Install [oMLX](https://github.com/jundot/omlx)**, 0.8.6rc2 or later (older versions can't read this build), and download `Jundot/DeepSeek-V4.1-Flash-1214-oQ2.5h-mtp` into it.
2. **Let the GPU hold the model**: `sudo sysctl iogpu.wired_limit_mb=249036` (243 GB). Without it, macOS can compress the model while it loads and then kill oMLX. A reboot resets it, so have a LaunchDaemon set it at boot. Also set `memory_guard_tier` to `aggressive` under `memory` in `~/.omlx/settings.json`, so oMLX uses that room, and restart oMLX.
3. **Give the model these settings in oMLX** (`~/.omlx/model_settings.json`, or its admin page) and leave the rest at the defaults:

   ```json
   "DeepSeek-V4.1-Flash-1214-oQ2.5h-mtp": {
     "max_context_window": 196608,
     "max_tokens": 65536,
     "temperature": 1.0,
     "top_p": 1.0,
     "top_k": 0,
     "deepseek_v41_engram_ssd_offload": true,
     "mtp_enabled": true,
     "is_default": true
   }
   ```

   Keep's nightly memory curation can send prompts of around 100,000 tokens and get 35,000 back, thinking included, so don't set the first two much lower: a reply cut short saves no memory.
4. **Point Keep at it** in `config.yaml`, and restart Keep:

   ```yaml
   local_backend: openai
   openai_compatible:
     model: DeepSeek-V4.1-Flash-1214-oQ2.5h-mtp
     # base_url: http://127.0.0.1:8000/v1   # only if oMLX is on another port or machine
     # api_key: ...                         # only if you gave oMLX a key
   ```

   Set no `sampling` there: the values in step 3 are the model's.

## Setting up another model or server

Easiest: ask Keep to move you to local — it flips the switch and walks you through the rest. 

By hand:

1. **Start the model server** — oMLX, Ollama (`ollama serve`) or [DwarfStar](#reference-deepseek-on-dwarfstar).
2. **Set `local_backend`** in `config.yaml` (`openai`, `ollama` or `ds4`), plus `base_url` in the matching section
   if the server is elsewhere, and for oMLX `openai_compatible.model` (the folder's name under `~/.omlx/models/`) (see [config.example.yaml](../config.example.yaml)).
3. **Restart Keep.** `local_backend: none` goes back to the cloud.

## Telemetry
Note that **Telemetry** is on by default and sends usage stats to our servers (see [Privacy](../readme.md#privacy)), set `telemetry.enabled: false` to disable.

## Reference: DeepSeek on DwarfStar

What we recommended before oMLX: DeepSeek V4.1 Flash 1017, with vision, on [DwarfStar](https://github.com/antirez/ds4). It still works with Keep, and at 128 GB it needs less memory than the 1214 setup above.

Run DwarfStar from the `keep` branch of our fork, [maciekd/ds4](https://github.com/maciekd/ds4/tree/keep). This branch contains a number of performance optimizations that make normal requests go from ~16 s to ~0.4 s on an M5 Ultra. `scripts/local_ds4_start.sh` needs this branch — upstream lacks its `--kv-cache-cold-anchor` flag. Clone it beside Keep, build, download the model and start it:

```bash
git clone -b keep https://github.com/maciekd/ds4 ../ds4 && cd ../ds4 && make
./download_model.sh ds41f-q2 && ./download_model.sh ds41f-vision
cd - && scripts/local_ds4_start.sh            # or: scripts/local_ds4_start.sh gguf/<another model>.gguf
```

Then set `local_backend: ds4` in `config.yaml` and restart Keep. The `ds4:` section is only needed if the server runs on another machine. DwarfStar and oMLX both use port 8000 by default, so stop one before you start the other.

<img src="https://count.keep-ai.dev/local-ai.gif" width="1" height="1" alt="">
