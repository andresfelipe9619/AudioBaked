# 🎧 AudioBaked

> Transcribe, analyze, and subtitle your audio & video files (or links) with speaker diarization, directly from the command line.

**AudioBaked** is a Python toolkit for automated transcription and analysis of media files. It uses [WhisperX](https://github.com/m-bain/whisperX) for word-aligned, speaker-separated transcripts, can download media straight from a link with [yt-dlp](https://github.com/yt-dlp/yt-dlp), and can optionally send the transcript to an AI model (OpenAI, or any OpenAI-compatible server such as Ollama) for a structured analysis.

**Quick start** (needs Python 3.9+ and `ffmpeg`):

```bash
pip install -r requirements.txt
python main.py my_video.mp4 --export-only
```

Or install the `audiobaked` command (`pip install ".[whisperx]"`, then `audiobaked my_video.mp4 --export-only`), or skip the setup with [Docker](#-docker).

You get `output/my_video/my_video.txt`, `.srt` and `.vtt`. Add `--analyze` for an AI report, `--action-items` for a to-do list, `--burn --karaoke` for reel-style captions, or pass a YouTube or Instagram link instead of a file. Prefer clicking? Run `python webui.py`.

It ships a web UI and five command-line tools. From a checkout run them as `python <script>`; after `pip install .` they are also commands (in brackets):

| Script                 | What it does                                                                                       |
|------------------------|----------------------------------------------------------------------------------------------------|
| `webui.py` (`audiobaked-web`) | A local web page: drag-and-drop files or paste links, then preview and download the results.       |
| `main.py` (`audiobaked`) | The main pipeline: WhisperX transcription + diarization, subtitles, burn-in, GPT analysis, URLs.   |
| `transcribe_mlx.py` (`audiobaked-mlx`) | Batch transcription of Spanish (Latin American) audio on Apple Silicon with Whisper large-v3 (mlx), with optional speaker labels. |
| `clean_transcripts.py` (`audiobaked-clean`) | A conservative post-pass: apply your own entity fixes and reflow transcripts into paragraphs.     |
| `speakers.py` (`audiobaked-speakers`) | Replace `SPEAKER_00` labels with real names in transcripts you already have.                     |
| `ask.py` (`audiobaked-ask`) | Ask questions across all your transcripts ("what did the client say about the budget?").          |

---

## ✨ Features

### Input
- **🎙️ Local files:** Any audio/video format `ffmpeg` can read (`.mp4`, `.mov`, `.mkv`, `.mp3`, `.wav`, `.m4a`, …).
- **🔗 URLs:** Instagram, YouTube, TikTok, X/Twitter, Facebook, Vimeo and anything else yt-dlp supports. Media is downloaded to a temporary folder and **deleted after processing** (keep it with `--keep-media DIR`).
- **📋 Batches:** Pass several files and/or URLs at once, or a `--urls` list file. A failing item does not stop the batch; a summary of failures is printed at the end.
- **⏭️ Re-runs are cheap:** Steps whose output already exists are skipped: a file or link that was already transcribed is not transcribed (or downloaded) again, so you can re-run a batch after a failure, or add `--analyze` later and only the analysis runs. `--force` redoes everything.
- **👀 Watch a folder:** `--watch ~/Zoom` keeps running and processes each new recording once it has finished being written, with whatever other options you pass.
- **🍪 Login-gated content:** Reuse your browser session with `--cookies-from-browser chrome` (or a `cookies.txt` via `--cookies`).

### Web UI (`webui.py`)
- **🖱️ Drag and drop:** Drop audio/video files or paste links, pick the options, and press *Bake it*.
- **🎛️ Same features as the CLI:** model, language, vocabulary, number of speakers, speaker names (given or guessed), AI analysis with a preset, action items, burned-in and karaoke subtitles with a style, translation, chapters, highlight clips, and *Redo if already done*.
- **📊 Job list:** Jobs run one at a time in the background; the page shows queued/running/done/failed with elapsed time and errors. The list is saved, so it survives a restart.
- **📜 Live logs:** A running job shows its progress messages as they happen; finished jobs keep them under *Log*.
- **✏️ Transcript editor:** Fix words, move a line to the right speaker, delete noise and name the speakers while listening to the audio, and see each person's talk time. Saving rewrites the `.txt`, `.srt` and `.vtt`.
- **👁️ Preview & download:** Read transcripts, subtitles (`.srt`, `.vtt`), the analysis and action items (`.json`, `.csv`) in the page, or download any output file, such as the Word minutes (*Minutes* checkbox).
- **🔔 Notifications:** Set `AUDIOBAKED_WEBHOOK_URL` to a Slack (or Discord, n8n, Zapier…) webhook and get a message when each job finishes or fails, with the analysis summary and links. Works for the web UI, `--watch` and normal runs.
- **🔒 Access token:** Set `AUDIOBAKED_TOKEN` to share it on your network: the page asks for the token once, and scripts send it as a Bearer header.
- **🧹 No leftovers:** Uploaded files go to a temp folder and are deleted after processing. Outputs land in `--output-dir` as usual.

### Transcription (`main.py`)
- **🤖 WhisperX:** Batched Whisper transcription followed by forced alignment for accurate timestamps.
- **🌐 Language:** Detected automatically, or set it with `--language es` (faster, and avoids misdetection on short or noisy clips).
- **🗣️ Speaker diarization (optional):** With a Hugging Face token, every line is labelled (`SPEAKER_00`, `SPEAKER_01`, …). Without one, diarization is skipped and lines are labelled `SPEAKER_UNKNOWN` — transcription still works.
- **📚 Vocabulary hints:** Get names, brands and jargon spelled right: `--initial-prompt "Reunión con Ana Gómez sobre Supabase"` (or `--initial-prompt-file`, `WHISPER_INITIAL_PROMPT`) primes Whisper, and `--hotwords "Supabase, Next.js"` (or `WHISPER_HOTWORDS`) favours those words while decoding. The web UI has a *Vocabulary* field.
- **🔢 Speaker count hints:** Tell diarization how many people talk with `--num-speakers 2`, or bound it with `--min-speakers` / `--max-speakers`. This fixes the common "one speaker split in two" or "two speakers merged" mistakes.
- **🏷️ Speaker names:** Turn `SPEAKER_00` into `Ana` with `--speaker-names "Ana,Luis"` (in order of appearance: the first voice heard is Ana), explicit pairs, a JSON file, or `--guess-speaker-names` to let the AI find names in the conversation ("Hi, I'm Ana", "thanks, Luis"). Names go into the `.txt`, `.srt`, burned-in subtitles and the analysis, and the mapping is saved as `speakers.json`.
- **📊 Speaker stats:** With speaker labels, every run writes `<name>_speakers.csv`: talk time and share, turns, longest monologue (and when it starts), words and words per minute for each person. `--analyze` gets the same summary, so the report can say who dominated the call. The editor shows it too.
- **⚡ GPU when available:** Uses CUDA (`float16`) if present, otherwise CPU (`int8`).
- **⚙️ Model choice:** `--model tiny|base|small|medium|large…` to trade speed for accuracy.

### Outputs
- **📄 `.txt`, `.srt` and `.vtt`** transcripts with speaker labels, in one subfolder per input.
- **🎧 Audio extraction:** `--extract-audio` pulls the audio track into an `.mp3` before transcribing.
- **🧽 Audio cleanup:** `--clean-audio` reduces steady background noise (fans, AC, street) and evens out loudness before transcribing; `--clean-audio strong` for noisy rooms and phone calls. Timestamps still match the original.
- **🔥 Burned-in subtitles:** `--burn` renders a `_subtitled.mp4` copy of the video with `ffmpeg`.
- **💬 Readable subtitles:** Using word timings, long segments are cut into short cues (2 lines of 42 characters by default, at most 7 s, split at pauses), written as `.srt` and `.vtt` (for web players and YouTube). Tune with `--max-line-chars` / `--max-lines`.
- **🎤 Karaoke captions:** `--karaoke` also writes `<name>.ass`, where each word lights up as it's spoken, the reel style. With `--burn` it's what gets burned in.
- **🎨 Subtitle styles:** `--subtitle-style default|vertical|boxed|minimal` for burned-in subtitles, plus `--font`, `--font-size`, `--subtitle-color`, `--highlight-color`, `--subtitle-position`. Sizes follow the video, so a style looks the same at 720p, 4K or 1080×1920. `vertical` is made for reels: big uppercase captions, short lines, no speaker labels, raised above the app's buttons.
- **🧾 Source metadata:** For URL inputs, a `source.json` (URL, title, uploader, upload date, duration, description) is saved next to the transcript.

### Reels, YouTube & translation (need `OPENAI_API_KEY`)
- **🌍 Translation:** `--translate en` (or `en,pt-BR,fr`) writes `<name>.<lang>.srt`, `.vtt` and `.txt` with the original timings and speaker names. `--burn-language en` burns the translation into the video.
- **📑 YouTube chapters:** `--chapters` writes `<name>_chapters.txt` (`0:00 Intro`, `2:15 Pricing`, …), ready to paste into a description. Times are checked against the video and follow YouTube's rules (first at 0:00, at least 10 s apart).
- **✂️ Highlight clips:** `--clips 3` has the AI pick the 3 best self-contained moments (20–60 s by default) and cuts them into `<name>_clips/` with burned-in subtitles, starting and ending on sentence boundaries. `--clip-vertical` crops them to 9:16 for Reels, Shorts and TikTok.
- **🌊 Audiograms:** for audio without video (podcasts, voice notes, calls), `--audiogram best` makes short videos with the moving waveform, a title and the subtitles, square, 9:16 or 16:9, optionally over your cover art. Or give the moments yourself (`--audiogram 12:30-13:15`), or use `all`.

### Analysis
- **🧠 AI analysis:** `--analyze` sends the transcript to OpenAI (`o4-mini` by default, any model with `--analysis-model`) and saves the answer as `<name>_analysis.md`. What the analysis contains depends on the instructions you pick.
- **🧾 Prompt presets:** `--preset` picks ready-made instructions: `general` (default), `meeting`, `client-call` (requirements, to-do list, time & budget estimate), `interview`, `podcast`, `lecture`, `reel`. Reports are written in the transcript's language. Use `--prompt-file`, `OPENAI_SYSTEM_PROMPT`, or add your own presets as `.md` files.
- **☑️ Action items as data:** `--action-items` extracts every commitment (task, owner, due date, priority, notes) into `<name>_actions.json` and `<name>_actions.csv`, ready to import into Notion, Google Sheets, Excel or Trello. Works with or without `--analyze`, and on long transcripts.
- **📝 Meeting minutes (Word):** `--minutes` puts the analysis, the action items as a table and each person's talk time into `<name>_minutes.docx`, with the title, date, length and attendees at the top. It opens in Word, Google Docs, LibreOffice and Pages. No extra install needed.
- **🔌 Other providers:** Point `OPENAI_BASE_URL` at any OpenAI-compatible server — a local [Ollama](https://ollama.com) or LM Studio, OpenRouter, Groq… — to analyze with other models, or fully offline.
- **📚 Long transcripts:** Transcripts longer than one chunk (20,000 characters by default, `--chunk-chars`) are analyzed in parts: the model takes detailed notes on each chunk, then writes one report from all the notes. Those notes are saved as `<name>_analysis_notes.md`.
- **📄 Analyze existing transcripts:** `--analyze-transcript path/to/file.txt` skips transcription and analyzes a transcript you already have.
- **💰 Cost estimate:** Before any AI request, AudioBaked prints what each AI step will cost (requests, tokens, ≈ USD), and afterwards the real token usage. `--estimate` stops there without calling the AI; `--max-cost 0.50` skips the AI steps when the estimate is higher.

### Ask your recordings (`ask.py`)
- **🔎 Search everything:** Finds the passages that match a question across every transcript in `output/`, with the recording name, time and speaker names. Runs locally, accent-insensitive.
- **💬 Answers with sources:** With `OPENAI_API_KEY`, the AI adds search terms (synonyms and translations, so an English question finds a Spanish meeting) and answers citing each passage as `[1]`, `[2]`… so you can check it.
- Also in the web UI, under *Ask your recordings*.

### Spanish on Apple Silicon (`transcribe_mlx.py`)
- **🍎 GPU on Mac:** Runs Whisper large-v3 through [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) on the Apple GPU (WhisperX is CPU-only on macOS).
- **🇪🇸 Tuned decoding:** Spanish by default (`--language` for others), no conditioning on previous text (prevents repetition loops), temperature fallback.
- **🧩 Domain vocabulary:** Seed the decoder with names and jargon via `--initial-prompt`, `--initial-prompt-file` or `WHISPER_INITIAL_PROMPT`. Prompts are kept out of the repo.
- **🗣️ Speaker labels:** `--diarize` adds `SPEAKER_00:` labels with pyannote on the Apple GPU (needs `HF_TOKEN`, like `main.py`). Name them afterwards with `speakers.py`.
- Same URL, batch and cookie options as `main.py`.

### Cleanup (`clean_transcripts.py`)
- **🩹 Entity fixes:** Applies regex replacements from a local, gitignored `transcript_fixes.json`.
- **📐 Reflow:** Joins mlx-whisper's short segments into readable paragraphs (~4 sentences each).
- Writes `<name>.clean.txt` next to each input and leaves the original untouched.

---

## 🧱 Requirements

- Python 3.9 or higher
- `ffmpeg` installed and available in your `PATH`
- An OpenAI API key, or an OpenAI-compatible server — only for `--analyze` / `--analyze-transcript`
- A Hugging Face access token — only for speaker diarization
- Apple Silicon Mac — only for `transcribe_mlx.py`
- Or just Docker — see [Docker](#-docker)

---

## 🔧 Installation

**1. Clone the repository**

```bash
git clone https://github.com/andresfelipe9619/AudioBaked.git
cd AudioBaked
```

**2. Create a virtual environment (recommended)**

* macOS/Linux:
  ```bash
  python -m venv .venv
  source .venv/bin/activate
  ```

* Windows:
  ```bash
  python -m venv .venv
  .venv\Scripts\activate
  ```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

The same command works on macOS, Linux and Windows: `mlx-whisper` (only used by `transcribe_mlx.py`) is installed automatically on Apple Silicon Macs and skipped everywhere else.

**Or install it as a package**, which adds the `audiobaked`, `audiobaked-web`, `audiobaked-ask`, `audiobaked-speakers`, `audiobaked-clean` and `audiobaked-mlx` commands, usable from any folder:

```bash
pip install ".[whisperx]"        # everything main.py needs
pip install .                    # lighter: analysis, ask, speakers, cleanup and the web UI, no transcription
pip install ".[mlx,diarize]"     # Apple Silicon: transcribe_mlx.py with --diarize
pip install -e ".[whisperx,dev]" # editable, for working on the code
```

---

## 🐳 Docker

The image has `ffmpeg`, WhisperX, fonts for burned-in subtitles and the web UI. Models download on first use into the `models` volume, so they are kept between runs.

```bash
docker compose up --build        # web UI on http://127.0.0.1:7860, results in ./output
```

Or with plain `docker`, running the CLI on files in the current folder:

```bash
docker build -t audiobaked .
docker run --rm --env-file .env -v "$PWD:/data" -v audiobaked-models:/models audiobaked \
  audiobaked my_video.mp4 --export-only --analyze
```

- Settings come from `.env` (`--env-file .env`, or `env_file` in `docker-compose.yml`). Without a `.env`, remove `--env-file`.
- The image is CPU-only by default, which keeps it smaller. For an NVIDIA GPU, build with `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124` and run with `--gpus all` (needs the NVIDIA Container Toolkit).
- To open the web UI to other devices, set `AUDIOBAKED_TOKEN` in `.env` first (see [Sharing the web UI](#-sharing-the-web-ui)), then change the port line in `docker-compose.yml` to `"7860:7860"`.
- On a Mac, Docker can't use the Apple GPU: `transcribe_mlx.py` must run natively.
- The image includes NLTK's sentence data, so with the models already in the `models` volume it runs with no network at all. Building behind an HTTP proxy: add `--build-arg NLTK_ALLOW_PROXIED_URLOPEN=1`.
- Browser cookies (`--cookies-from-browser`) don't work inside the container. Export a `cookies.txt` and pass `--cookies cookies.txt` instead.

---

## 🧪 Tests

The test suite stubs WhisperX, torch and the AI client, so it runs in seconds without models, a GPU or API keys:

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

`ci/tests.yml` is a GitHub Actions workflow that runs the suite on Python 3.9 and 3.12 for every pull request and push to `main`. To turn it on, copy it to `.github/workflows/tests.yml`.

**End-to-end smoke test.** `tests/e2e` runs the real pipeline: WhisperX `tiny` on a few seconds of speech made with `espeak-ng`, with `--clean-audio`, then a re-run that must reuse the transcript. It also checks that `torch` and `torchaudio` match and that diarization imports. It needs the full install, `ffmpeg` and `espeak-ng`, and downloads about 150 MB of models the first time, so it only runs when asked:

```bash
sudo apt-get install espeak-ng      # macOS: brew install espeak-ng
AUDIOBAKED_E2E=1 python -m pytest tests/e2e -v
```

`ci/e2e.yml` runs it weekly, on demand, and on pull requests that touch dependencies or the transcription code (copy it to `.github/workflows/e2e.yml`).

---

## ⚙️ Configuration

Create a `.env` file in the project root (it is gitignored). Every variable is optional; set only what you use.

```
# OpenAI analysis (--analyze, --analyze-transcript)
OPENAI_API_KEY="sk-..."
AUDIOBAKED_ANALYSIS_MODEL="o4-mini"   # same as --analysis-model
# OPENAI_ORG_ID="org-..."             # only if your key belongs to several organizations
# OPENAI_BASE_URL="http://localhost:11434/v1"   # use an OpenAI-compatible server instead
AUDIOBAKED_PRESET="client-call"     # default --preset (see python main.py --list-presets)
# OPENAI_SYSTEM_PROMPT="..."          # your own instructions instead of a preset
# AUDIOBAKED_PROMPTS_DIR="~/audiobaked-prompts"   # folder with your own <name>.md presets

# Speaker diarization (main.py)
HF_TOKEN="hf_..."

# Default spoken language for main.py (same as --language; empty = auto-detect)
AUDIOBAKED_LANGUAGE="es"

# Chunk size for analyzing long transcripts (same as --chunk-chars)
AUDIOBAKED_CHUNK_CHARS="20000"

# Default style for burned-in subtitles (same as --subtitle-style)
# AUDIOBAKED_SUBTITLE_STYLE="vertical"

# Default browser for login-gated URLs (same as --cookies-from-browser)
AUDIOBAKED_COOKIES_FROM_BROWSER="chrome"

# Vocabulary hints: names, brands and jargon to spell right (all transcribers)
WHISPER_INITIAL_PROMPT="Reunión con ..."
# WHISPER_HOTWORDS="Supabase, Next.js"   # main.py / webui.py only
```

| Variable                          | Used by               | Purpose                                                                 |
|-----------------------------------|-----------------------|-------------------------------------------------------------------------|
| `OPENAI_API_KEY`                  | `main.py`             | Enables GPT analysis. Without it, analysis is skipped with a warning.   |
| `OPENAI_SYSTEM_PROMPT`            | `main.py`, `webui.py` | Your own analysis instructions. Used when no `--preset` / `--prompt-file` is given. |
| `AUDIOBAKED_PRESET`               | `main.py`, `webui.py` | Default preset when neither a flag nor `OPENAI_SYSTEM_PROMPT` is set (default `general`). |
| `AUDIOBAKED_PROMPTS_DIR`          | `main.py`, `webui.py` | Folder with your own presets (`<name>.md`); they can also override built-in ones. |
| `AUDIOBAKED_ANALYSIS_MODEL`       | `main.py`, `webui.py` | Default for `--analysis-model` (default `o4-mini`).                     |
| `OPENAI_ORG_ID`                   | `main.py`, `webui.py` | OpenAI organization to bill, if your key has several. Read by the OpenAI SDK. |
| `OPENAI_BASE_URL`                 | `main.py`, `webui.py` | Send analysis to an OpenAI-compatible server instead of OpenAI. Read by the OpenAI SDK. |
| `HF_TOKEN`                        | `main.py`             | Enables speaker diarization.                                            |
| `AUDIOBAKED_LANGUAGE`             | `main.py`             | Default for `--language`. Unset = auto-detect.                          |
| `AUDIOBAKED_COOKIES_FROM_BROWSER` | all three             | Default for `--cookies-from-browser`.                                   |
| `AUDIOBAKED_MAX_UPLOAD_MB`        | `webui.py`            | Maximum upload size per request (default 2048).                         |
| `AUDIOBAKED_WEBHOOK_URL`          | `main.py`, `webui.py` | Webhook to tell when each recording finishes or fails (default: none). See [Notifications](#-notifications). |
| `AUDIOBAKED_PUBLIC_URL`           | `webui.py`            | The address people open the web UI at (e.g. `https://audio.example.com`), so notifications can link to the editor and files. |
| `AUDIOBAKED_TOKEN`                | `webui.py`            | Access token the web UI and its API ask for (default: none, no login). See [Sharing the web UI](#-sharing-the-web-ui). |
| `AUDIOBAKED_LISTEN_COPY`          | `webui.py`            | `0` = don't keep a `<name>_listen.m4a` for the editor's player (default: keep it). |
| `AUDIOBAKED_DOUBT_SCORE`          | `webui.py`            | The editor flags words with a WhisperX score below this (default `0.5`). |
| `AUDIOBAKED_FIXES_FILE`           | `webui.py`            | Where the editor's *Remember* saves fixes (default: `transcript_fixes.json` in the folder the server runs from). |
| `AUDIOBAKED_CHUNK_CHARS`          | `main.py`, `webui.py` | Chunk size for analyzing long transcripts (default 20000).              |
| `WHISPER_INITIAL_PROMPT`          | all three             | Default decoder seed prompt (vocabulary hint).                          |
| `WHISPER_HOTWORDS`                | `main.py`, `webui.py` | Default for `--hotwords`.                                               |
| `AUDIOBAKED_SUBTITLE_STYLE`       | `main.py`, `webui.py` | Default for `--subtitle-style` (`default`, `vertical`, `boxed`, `minimal`). |
| `AUDIOBAKED_PRICE_IN` / `AUDIOBAKED_PRICE_OUT` | `main.py` | Price per 1M input / output tokens in USD, for cost estimates. Overrides the built-in OpenAI table; set them for other providers. |

**Analyzing with another provider:** set `OPENAI_BASE_URL` to the server's OpenAI-compatible endpoint, `OPENAI_API_KEY` to its key (any non-empty value for local servers), and pick one of its models:

```bash
# Local and free, with Ollama (ollama pull llama3.1)
OPENAI_BASE_URL="http://localhost:11434/v1" OPENAI_API_KEY="ollama" \
  python main.py --analyze-transcript meeting.txt --analysis-model llama3.1

# OpenRouter
OPENAI_BASE_URL="https://openrouter.ai/api/v1" OPENAI_API_KEY="sk-or-..." \
  python main.py --analyze-transcript meeting.txt --analysis-model <provider>/<model>
```

With a custom `OPENAI_BASE_URL`, instructions are sent with the `system` role, which those servers expect; OpenAI itself gets `developer`. Small local models write noticeably weaker reports than `o4-mini`; consider a larger `--chunk-chars` only if the model's context window allows it.

**Diarization setup** (`main.py`, and `transcribe_mlx.py --diarize`): create a token at [hf.co/settings/tokens](https://hf.co/settings/tokens) and accept the user conditions for [pyannote/speaker-diarization-community-1](https://hf.co/pyannote/speaker-diarization-community-1), the model current WhisperX uses. (Older WhisperX versions use [pyannote/speaker-diarization-3.1](https://hf.co/pyannote/speaker-diarization-3.1) and [pyannote/segmentation-3.0](https://hf.co/pyannote/segmentation-3.0) instead.)

You can also export variables in your shell instead of using `.env`:

```bash
export OPENAI_API_KEY="sk-..."
```

---

## 🚀 Usage — `main.py`

```bash
python main.py [FILE_OR_URL ...] [options]
```

### Options

| Flag                     | Description                                                                                       | Default    |
|--------------------------|---------------------------------------------------------------------------------------------------|------------|
| `FILE_OR_URL`            | One or more local files and/or URLs.                                                              | —          |
| `--model`                | Whisper model (`tiny`, `base`, `small`, `medium`, `large`, `large-v2`, `large-v3`, …).            | `medium`   |
| `--language`             | Spoken language code (`en`, `es`, `pt`, `fr`, …). Skips detection.                                 | auto-detect |
| `--output-dir`           | Where results go. One subfolder is created per input.                                             | `./output` |
| `--force`                | Redo every step, even ones whose output already exists (by default they are skipped).             | Off        |
| `--initial-prompt`       | Text with the names and terms to spell right (env `WHISPER_INITIAL_PROMPT`).                      | —          |
| `--initial-prompt-file`  | Read the initial prompt from a file (wins over `--initial-prompt`).                               | —          |
| `--hotwords`             | Words to favour while decoding, e.g. `"Supabase, Next.js"` (env `WHISPER_HOTWORDS`).              | —          |
| `--num-speakers`         | Exact number of speakers, if you know it. Needs `HF_TOKEN`.                                       | auto       |
| `--min-speakers` / `--max-speakers` | Lower / upper bound on the number of speakers. Needs `HF_TOKEN`.                       | auto       |
| `--speaker-names`        | `"Ana,Luis"` in order of appearance, or `"SPEAKER_01=Luis,SPEAKER_00=Ana"`.                       | —          |
| `--speaker-names-file`   | JSON file mapping labels to names, e.g. `{"SPEAKER_00": "Ana"}`.                                  | —          |
| `--guess-speaker-names`  | Let the AI model read names from the conversation. Needs `OPENAI_API_KEY`. Explicit names win.    | Off        |
| `--extract-audio`        | Extract the audio to `.mp3` first, and transcribe that.                                           | Off        |
| `--clean-audio [LEVEL]`  | Reduce noise and normalize loudness before transcribing: `light` (the default when given) or `strong`. | Off   |
| `--keep-clean-audio`     | Also save the cleaned audio as `<name>_clean.wav`, to hear what was transcribed.                  | Off        |
| `--listen-copy`          | Save a small `<name>_listen.m4a` (about 0.35 MB a minute) so the web UI's editor can play it. The web UI does this by default. | Off |
| `--watch DIR`            | Keep running and process every new recording that appears in `DIR`, with the other options. Takes no files. | —  |
| `--watch-interval`       | Seconds between checks for new files.                                                             | `10`       |
| `--watch-recursive`      | Also watch the folders inside `DIR`.                                                              | Off        |
| `--watch-existing`       | On the first run on `DIR`, also process the files already in it (by default they are only noted). | Off        |
| `--notify URL`           | POST each finished or failed recording to this webhook (Slack-compatible). See [Notifications](#-notifications). | `AUDIOBAKED_WEBHOOK_URL` |
| `--burn`                 | Burn subtitles into a copy of the video. Ignored with `--extract-audio` or `--export-only`.       | Off        |
| `--karaoke`              | Also write `<name>.ass` with word-by-word highlighting; `--burn` then burns that.                  | Off        |
| `--max-line-chars`       | Characters per subtitle line (try `32` for vertical 9:16 video).                                  | `42`       |
| `--max-lines`            | Lines per subtitle cue.                                                                           | `2`        |
| `--subtitle-style`       | Burn-in look: `default`, `vertical` (reels), `boxed`, `minimal`.                                  | `default`  |
| `--font` / `--font-size` | Font name (must be installed) and size in pixels at 1080p (scaled to the video).                  | per style  |
| `--subtitle-color` / `--highlight-color` | Text and karaoke highlight colours, `#RRGGBB`.                                    | per style  |
| `--subtitle-position`    | `bottom`, `middle` or `top`.                                                                      | per style  |
| `--speaker-labels` / `--no-speaker-labels` | Show speaker names in burned subtitles.                                         | per style  |
| `--translate`            | Translate subtitles and transcript: `en`, or several like `en,pt-BR`. Needs `OPENAI_API_KEY`.     | —          |
| `--burn-language`        | Burn this `--translate` language instead of the original.                                         | —          |
| `--chapters`             | Write YouTube chapters to `<name>_chapters.txt`. Needs `OPENAI_API_KEY`.                          | Off        |
| `--clips`                | Cut the N best moments into `<name>_clips/` with burned-in subtitles. Needs a video and `OPENAI_API_KEY`. | `0`  |
| `--clip-min` / `--clip-max` | Clip length bounds, in seconds.                                                                | `20` / `60` |
| `--clip-vertical`        | Crop clips to 9:16 (1080×1920) and use the `vertical` style.                                      | Off        |
| `--audiogram WHAT`       | Captioned waveform videos into `<name>_audiograms/`: `best` (the AI picks `--clips N` moments, default 3; reuses an earlier `<name>_clips.json`), `all`, or times like `1:20-2:05,5:00-5:30`. | — |
| `--audiogram-shape`      | `square` (1080×1080), `vertical` (1080×1920) or `wide` (1920×1080).                               | `square`   |
| `--audiogram-image FILE` | Background picture, such as the podcast cover (darkened so the text stays readable).             | —          |
| `--audiogram-color`      | Background colour without an image.                                                              | `#1F1D1A`  |
| `--export-only`          | Only write the transcript and subtitle files; never render video.                                 | Off        |
| `--analyze`              | Send the transcript to the AI model and save `<name>_analysis.md`.                                | Off        |
| `--analyze-transcript`   | Analyze an existing `.txt` transcript instead of transcribing. The report is saved next to it.    | —          |
| `--preset`               | Analysis instructions: `general`, `meeting`, `client-call`, `interview`, `podcast`, `lecture`, `reel`, or your own. | `general`  |
| `--prompt-file`          | Use the analysis instructions in this file (wins over `--preset`).                                | —          |
| `--list-presets`         | Show the available presets and exit.                                                              | —          |
| `--analysis-model`       | Model used for the analysis (`o4-mini`, `gpt-5-mini`, `llama3.1`, …).                             | `o4-mini`  |
| `--action-items`         | Extract action items to `<name>_actions.json` and `<name>_actions.csv`. Needs `OPENAI_API_KEY`.    | Off        |
| `--minutes`              | Write `<name>_minutes.docx` from the analysis, action items and talk time. Best with `--analyze --action-items`; works with `--analyze-transcript` too. | Off |
| `--chunk-chars`          | Analyze transcripts longer than this many characters in chunks.                                   | `20000`    |
| `--estimate`             | Print the estimated cost of the AI steps and make no AI request (transcription still runs).       | Off        |
| `--max-cost`             | Skip an input's AI steps when their estimated cost is over this many USD.                         | —          |
| `--urls`                 | Text file with one URL per line (blank lines and `#` comments ignored).                           | —          |
| `--cookies-from-browser` | Browser session for login-gated sites, e.g. `chrome`, `firefox`, `"chrome:Profile 1"`.            | env / Off  |
| `--cookies`              | Netscape `cookies.txt` file (alternative to `--cookies-from-browser`).                            | —          |
| `--keep-media`           | Save downloaded media to this folder instead of deleting it.                                      | Off        |

### Examples

**Transcribe a video and burn subtitles:**

```bash
python main.py my_video.mp4 --burn
```

**Extract audio, transcribe, and analyze a client call:**

```bash
python main.py my_client_call.mp4 --extract-audio --analyze
```

**Transcript files only for a podcast:**

```bash
python main.py my_podcast.mp3 --export-only
```

**Burn subtitles and analyze:**

```bash
python main.py my_presentation.mov --burn --analyze
```

**Faster model, custom output folder, several files:**

```bash
python main.py clip1.mp4 clip2.mp4 --export-only --model small --output-dir ./exports
```

**A two-person interview (helps diarization a lot):**

```bash
python main.py interview.mp3 --export-only --num-speakers 2
```

**Name the speakers (Ana talks first), or let the AI find the names:**

```bash
python main.py interview.mp3 --num-speakers 2 --speaker-names "Ana,Luis" --analyze
python main.py team_call.mp4 --guess-speaker-names --export-only
```

**Get names and jargon spelled right:**

```bash
python main.py call.m4a --language es --initial-prompt "Llamada con Ana Gómez de ACME sobre Supabase y Next.js"
python main.py call.m4a --hotwords "Supabase, Next.js, ACME" --initial-prompt-file prompts_local/acme.txt
```

The initial prompt works best as a natural sentence in the spoken language. Keep client-specific prompt files out of the repo.

**Force the language (skip auto-detection):**

```bash
python main.py entrevista.mp4 --language es --export-only
```

**Analyze an existing transcript (no media processing):**

```bash
python main.py --analyze-transcript ./output/meeting/meeting.txt
```

**Pick the kind of report:**

```bash
python main.py client_call.m4a --analyze --preset client-call   # requirements, to-do list, time & budget
python main.py class.mp4 --analyze --preset lecture              # study notes + review questions
python main.py --analyze-transcript notes.txt --prompt-file my_prompt.md
```

**Action items into a spreadsheet or Notion:**

```bash
python main.py team_sync.mp4 --speaker-names "Ana,Luis" --action-items      # → team_sync_actions.csv
python main.py --analyze-transcript notes.txt --action-items
```

In Notion, use *Import → CSV* to turn `<name>_actions.csv` into a task database.

**Minutes to send after the meeting:**

```bash
python main.py team_sync.mp4 --language es --analyze --preset meeting --action-items --minutes
```

`team_sync_minutes.docx` has:
- the title (the video's title for a URL, else the analysis's first heading, else the file name), date, length and attendees;
- the analysis: summary, decisions and the rest, with its headings, lists and tables;
- the action-item table, where the analysis had its own action items;
- talk time per person, when speakers were labelled.

Labels are in Spanish when `--language es` is set or the analysis is in Spanish, otherwise English. Run it again after editing the transcript or renaming speakers, and the minutes are rebuilt, without transcribing again.

**Audiograms for a podcast episode:**

```bash
python main.py episode.mp3 --audiogram best --clips 3 --audiogram-shape vertical --audiogram-image cover.jpg --karaoke
python main.py episode.mp3 --audiogram 12:30-13:15                  # the moment you choose
```

Each audiogram has the title at the top (the AI's hook title for `best`, otherwise the episode's title or the file name), the waveform in the middle, the subtitles below and a thin progress bar along the bottom. The waveform and the karaoke highlight use the subtitle style's highlight colour (`--highlight-color`). Subtitles use the `vertical` style (big, uppercase) unless you pick another with `--subtitle-style`. Running again with the same `--audiogram` and shape skips the work; change either, or add `--force`, to make new ones. A transcript made earlier is reused. For a URL, the audio is downloaded again only if the folder has no copy of it.

**Karaoke captions for a vertical reel:**

```bash
python main.py reel.mp4 --burn --karaoke --max-line-chars 28
```

Already transcribed it without `--karaoke`? Run the same command again: the `.ass` file is made from `<name>_segments.json`, without transcribing again (add `--force` if `_subtitled.mp4` already exists, to re-burn it).

**Check the AI cost first:**

```bash
python main.py long_workshop.mp4 --analyze --action-items --chapters --estimate   # transcribes, prints the estimate, no AI calls
python main.py --urls urls.txt --analyze --max-cost 0.25                          # skip the AI for anything pricier
```

Estimates use about 1 token per 3.6 characters (exact if `tiktoken` is installed) and OpenAI's published prices at the time of writing; reasoning models (`o4-mini`, `gpt-5`, …) are counted with about 3× extra hidden output tokens. Treat them as ballpark figures and check [openai.com/api/pricing](https://openai.com/api/pricing). With `OPENAI_BASE_URL`, prices are unknown unless you set `AUDIOBAKED_PRICE_IN` / `AUDIOBAKED_PRICE_OUT`.

**Styled subtitles:**

```bash
python main.py talk.mp4 --burn --subtitle-style boxed
python main.py reel.mp4 --burn --karaoke --subtitle-style vertical --highlight-color "#00E5FF"
python main.py talk.mp4 --burn --font "Montserrat" --font-size 60 --subtitle-position top --no-speaker-labels
```

Fonts come from your system (`fc-list` on Linux, Font Book on macOS). If a font isn't installed, ffmpeg quietly uses a similar one.

**Subtitles in other languages:**

```bash
python main.py entrevista.mp4 --translate en,pt-BR              # entrevista.en.srt, entrevista.pt-BR.srt, ...
python main.py entrevista.mp4 --translate en --burn --burn-language en
```

**YouTube chapters and highlight clips from a long video:**

```bash
python main.py podcast_ep12.mp4 --chapters --clips 5 --clip-vertical --karaoke
```

This writes `podcast_ep12_chapters.txt`, five 9:16 clips with karaoke captions in `podcast_ep12_clips/`, and `podcast_ep12_clips.json` with each clip's time, title and why it was picked. Not happy with the picks? Delete `_clips.json` (or add `--force`) and run again. The transcript is reused.

**Transcribe a reel straight from a URL (media deleted afterwards):**

```bash
python main.py "https://www.instagram.com/reel/XXXXXXXX/" --export-only --cookies-from-browser chrome
```

**Batch a list of URLs and keep the downloads:**

```bash
python main.py --urls urls.txt --export-only --keep-media ./media
```

When a URL is processed, only the audio is downloaded unless `--burn` or `--clips` needs the video.

**Process every new Zoom or OBS recording automatically:**

```bash
python main.py --watch ~/Documents/Zoom --watch-recursive --language es --analyze --action-items --preset meeting
```

It checks every 10 seconds and starts on a file once its size has stopped changing, so recordings still being written are left alone. Stop it with Ctrl+C. What was processed is kept in `<output-dir>/.audiobaked-watch.json`, so a restart picks up where it left off. The first time, files already in the folder are only noted (add `--watch-existing` to process them too). A file that fails is not retried until it changes. With `--watch-recursive`, files in subfolders are named after their folder too (`2024-05-02 Standup/zoom_0.mp4` → `output/2024-05-02 Standup_zoom_0/`), so recordings that share a file name, as Zoom's often do, don't overwrite each other. Add a webhook ([Notifications](#-notifications)) to hear when each one is ready.

### 🔁 Re-runs and `--force`

AudioBaked checks the input's output folder before each step and skips the ones already done:

| Step | Skipped when this exists | Notes |
|------|--------------------------|-------|
| Transcription | `<name>.txt` and `<name>.srt` | For URLs, the earlier folder is found through its `source.json`, and nothing is downloaded. |
| Missing subtitle formats | — | A `.vtt` or karaoke `.ass` that an older run didn't make is created from `<name>_segments.json`, keeping speaker names. |
| Speaker names | never skipped | Names are applied to the saved transcript, so you can add them later. |
| Speaker stats | never skipped | Cheap, and rewritten so new names show up. |
| Translation | `<name>.<lang>.srt` | One check per language. |
| Burn-in | `<name>_subtitled.mp4` | For a URL, the video is downloaded again only if this is missing. To try another style, add `--force` or delete it. |
| Chapters | `<name>_chapters.txt` | |
| Clips | `<name>_clips.json` | For a URL, the video is downloaded again only if this is missing. |
| Audiograms | `<name>_audiograms.json` | Only when it was made with the same `--audiogram` and `--audiogram-shape`. |
| Analysis | `<name>_analysis.md` | |
| Action items | `<name>_actions.json` | |
| Minutes | never skipped | Cheap, and rebuilt from the latest analysis, action items and names. |

So `python main.py call.mp4` followed by `python main.py call.mp4 --analyze --action-items` transcribes once. Add `--force` to redo everything (for example after changing `--model`, `--language`, the vocabulary or speaker hints), or delete one output file to redo just that step.

> **Cookies notes**
> - Cookies are read locally by yt-dlp and only sent to the site being downloaded. Never commit `cookies.txt` (it is gitignored).
> - macOS asks once for Keychain access to decrypt Chrome cookies; allow it.
> - On Windows, recent Chrome versions block cookie extraction; use `--cookies-from-browser firefox` or export a `cookies.txt` with a browser extension and pass `--cookies cookies.txt`.
> - Keep batches small for Instagram (it rate-limits automated downloads), and only transcribe content you are allowed to use.

### 🧾 Output files

Each input gets its own folder, `<output-dir>/<input name>/`, containing:

| File                       | Created when                                    |
|----------------------------|-------------------------------------------------|
| `<name>.srt` / `<name>.vtt` | Always — subtitles with speaker labels, split into readable cues (`.vtt` is what web players and YouTube take). |
| `<name>.txt`               | Always — one `SPEAKER: text` line per segment.  |
| `<name>_segments.json`     | Always — timed segments and words, used to re-make subtitles without re-transcribing. |
| `<name>.ass`               | `--karaoke` — word-highlighted subtitles.       |
| `<name>_burn.ass`          | `--burn` — the styled subtitles that were burned in. |
| `<name>.<lang>.srt` / `.vtt` / `.txt` | `--translate` — one set per language. |
| `<name>_chapters.txt`      | `--chapters` — YouTube chapters.                |
| `<name>_clips/` + `<name>_clips.json` | `--clips` — the clip videos, and each clip's time, title and reason. |
| `<name>_audiograms/` + `<name>_audiograms.json` | `--audiogram` — the waveform videos, and each one's time and title. |
| `speakers.json`            | Speaker names were given or guessed — the label → name mapping. |
| `<name>_speakers.csv`      | Speakers were labelled (`HF_TOKEN`) — talk time, share, turns, longest turn, words per minute. |
| `<name>.mp3`               | `--extract-audio`                               |
| `<name>_clean.wav`         | `--clean-audio --keep-clean-audio`              |
| `<name>_listen.m4a`        | `--listen-copy`, or any web UI job — audio for the transcript editor. |
| `<name>_subtitled.mp4`     | `--burn`                                        |
| `<name>_analysis.md`       | `--analyze`                                     |
| `<name>_analysis_notes.md` | `--analyze` on a transcript longer than one chunk — the per-chunk notes. |
| `<name>_actions.json` / `.csv` | `--action-items` — task, owner, due, priority, notes. |
| `<name>_minutes.docx`      | `--minutes` — the minutes as a Word document.   |
| `source.json`              | The input was a URL.                            |

---

## 🖱️ Usage — `webui.py`

```bash
python webui.py
```

Then open [http://127.0.0.1:7860](http://127.0.0.1:7860).

| Flag           | Description                                                              | Default     |
|----------------|--------------------------------------------------------------------------|-------------|
| `--host`       | Interface to bind. Use `0.0.0.0` to reach it from other devices.         | `127.0.0.1` |
| `--port`       | Port to listen on.                                                       | `7860`      |
| `--output-dir` | Where results go. One subfolder per input.                               | `output`    |
| `--token`      | Ask for this access token. Prefer `AUDIOBAKED_TOKEN`: a flag shows in the process list. | `AUDIOBAKED_TOKEN` |
| `--notify URL` | POST each finished, failed or cancelled job to this webhook. See [Notifications](#-notifications). | `AUDIOBAKED_WEBHOOK_URL` |

- Uses the same `.env` as `main.py`: `OPENAI_API_KEY` enables the *AI analysis* box (which shows the model from `AUDIOBAKED_ANALYSIS_MODEL`; `OPENAI_BASE_URL` works here too), `HF_TOKEN` enables speaker labels, `AUDIOBAKED_LANGUAGE` pre-fills the language, `AUDIOBAKED_COOKIES_FROM_BROWSER` is used for login-gated links.
- *Burn subtitles* only applies to video files; audio files just get transcripts.
- *Karaoke subtitles* adds the word-highlighted `.ass` file, and burns it in when *Burn subtitles* is on. The style menu sets how burned subtitles and clips look.
- *Translate to* takes language codes (`en, pt-BR`); *highlight clips* sets how many clips to cut (tick *9:16* for vertical); *YouTube chapters* writes the chapter list. Clip videos are listed with the other files.
- *Clean up noisy audio* runs `--clean-audio` (light) before transcribing.
- Re-uploading a file that was already processed reuses its transcript; tick *Redo if already done* to start over.
- *Speakers* sets the exact number of speakers (needs `HF_TOKEN`); leave it empty to detect automatically.
- *Speaker names* takes names in order of appearance (`Ana, Luis`); *Guess names with AI* reads them from the conversation.
- *Action items* writes the JSON and CSV files; both can be previewed in the page.
- *Ask your recordings* (below the jobs) searches every transcript in the output folder and, with `OPENAI_API_KEY`, answers with numbered sources you can expand.
- The preset menu under *AI analysis* picks the kind of report. It starts on `AUDIOBAKED_PRESET`, or on "custom" when `OPENAI_SYSTEM_PROMPT` is set.
- While a job runs, its card shows the log as it happens (AudioBaked's own messages; WhisperX's progress bars stay in the terminal). Finished jobs keep it under *Log*.
- The job list is saved to `<output-dir>/.audiobaked-jobs.json` and restored when the server starts. A job the server was running when it stopped comes back as *interrupted*: add it again. *×* removes a finished job from the list; its files stay.
- A running job shows a **step bar** above its log: Download (URLs), Transcribe, Align, Speakers (with `HF_TOKEN`), AI (analysis, action items, names, translation, chapters, clip picks; with `OPENAI_API_KEY`) and Video (burning, clips). Finished steps get a ✓. A step the job skips, such as transcribing when the transcript already exists, is passed over.
- **Cancel** stops a job. A queued job is dropped at once and its upload deleted. A running job stops at its next step: the step in progress (a download, the transcription, a video render) finishes first, so it can take a while on a long recording. Files it already wrote stay in the output folder, and running it again picks up from them.
- **Transcript editor:** *✏️ Edit transcript* on a finished job, or *Transcript editor* at the top of the page (`/edit`) for any recording in the output folder:
  - Click a time to play from there; the line being played is highlighted.
  - Fix a line's text, pick its speaker, or clear it to delete it. Name the speakers at the top. *Save* (or Ctrl/⌘+S) rewrites `<name>.txt`, `.srt`, `.vtt` (and the karaoke `.ass`), `_segments.json` and `speakers.json`. Subtitles keep the line length of the first run.
  - An edited line keeps its start and end, but its words are spread evenly over it, so karaoke timing for that line is approximate.
  - **Split and join:** *Enter* (or ✂) splits a line at the cursor, for example where a second speaker starts; pick the new line's speaker. *Backspace* at the start of a line (or ⤒) joins it to the line above. A split is cut at the word timings, so both halves stay in sync as long as the number of words is the same. A line you have just split can only be joined back to its other half until you save.
  - **Ask this recording:** a question box that answers from this transcript as last saved. Each citation (*[3] 0:52*) plays that line. Without `OPENAI_API_KEY` it lists the matching passages. It works like `ask.py --recording`.
  - **Talk time:** under the speaker names, a table of each person's share, time, turns and longest turn (click it to play that turn), as last saved. Saving updates it and `<name>_speakers.csv`.
  - **Hard-to-hear words:** words WhisperX aligned with a low score are listed under their line (⚠ *hard to hear*). Click one to play from just before it; *⚠ N doubtful words · Next* jumps to the next such line. *Flag below* sets the score cut-off (default 0.5, or `AUDIOBAKED_DOUBT_SCORE`). A line's flags go away once you edit its words. They need a `_segments.json` with word scores, so transcripts made before word timings were saved, or with mlx without word timestamps, have none.
  - **Find & replace:** replace a misheard word or name in every line (whole words, any case). Tick *Remember in transcript_fixes.json* to add it to the fixes `clean_transcripts.py` applies, so future transcripts get it too. The file is the server's `transcript_fixes.json` (`AUDIOBAKED_FIXES_FILE` to change).
  - The analysis, translations, chapters, clips and burned video are not redone. Delete the ones you want updated and run `main.py` on the file again: only those are made, from the edited transcript.
  - Web UI jobs keep a small `<name>_listen.m4a` for the player (`AUDIOBAKED_LISTEN_COPY=0` to turn this off). For recordings made with the CLI, it plays `<name>.mp3` (`--extract-audio`), `<name>_clean.wav`, or a `--listen-copy`, if any.
- Upload limit: 2 GB per request (`AUDIOBAKED_MAX_UPLOAD_MB` to change).

### 🔒 Sharing the web UI

By default the web UI has no login and only listens on `127.0.0.1`. To use it from other devices, give it an access token and listen on all interfaces:

```bash
python -c "import secrets; print(secrets.token_urlsafe(18))"   # make a token
```

```bash
AUDIOBAKED_TOKEN=paste-the-token python webui.py --host 0.0.0.0
```

- The page asks for the token once, then keeps you logged in for 30 days with a cookie (HttpOnly, SameSite=Strict, and it holds a value derived from the token, not the token). *Log out* is at the top of the page.
- Scripts send it as a header: `curl -H "Authorization: Bearer $AUDIOBAKED_TOKEN" http://host:7860/api/jobs`.
- A wrong token waits a second before answering, to slow down guessing. Use a long random token; the server warns about one under 12 characters, and about `--host 0.0.0.0` with no token.
- The token isn't encrypted on the way. On a network you don't trust, put the server behind HTTPS (a reverse proxy such as Caddy or nginx); the cookie is then marked Secure.
- Changing the token logs everyone out.

> ⚠️ Without a token, anyone who can reach the port can use the web UI. Keep the default `127.0.0.1` unless you set one.

### 🔔 Notifications

Set a webhook in `.env` and AudioBaked posts a message each time a recording finishes, fails or is cancelled: from the web UI, `main.py --watch`, and plain `main.py` runs (one message per input).

```bash
AUDIOBAKED_WEBHOOK_URL=https://hooks.slack.com/services/T000/B000/XXXX
AUDIOBAKED_PUBLIC_URL=https://audio.example.com   # optional, web UI only: adds links
```

In Slack it looks like:

> ✅ **client_call** is ready (12 min 4 s)
> Source: client_call.mp4
> The client approved the Q3 budget; Ana sends the contract by Friday.
> Open in the editor · Files: client_call.txt, client_call.srt, client_call_analysis.md, …

- **Slack:** create an *Incoming Webhook* (Slack app → Incoming Webhooks) and paste its URL.
- **Discord:** use the channel's webhook URL with `/slack` at the end.
- **Anything else** (n8n, Zapier, Make, Home Assistant, your own server): the body is JSON with `text` and an `audiobaked` object holding `recording`, `status` (`done`, `failed` or `cancelled`), `source`, `files`, `error`, `seconds`, `summary`, `editor_url` and `file_urls`.
- The summary is the *Summary* section of `<name>_analysis.md`, when `--analyze` ran, cut to 500 characters. The message goes to the webhook's service, so leave the webhook unset for recordings that must not leave your machine.
- Links appear only with `AUDIOBAKED_PUBLIC_URL`, and, when the web UI has a token, work in a browser where you are logged in.
- A webhook that fails or is slow never stops the work: the failure is printed (and, in the web UI, added to the job's log). `--notify URL` overrides the variable for one run.

---

## 🍎 Usage — `transcribe_mlx.py` (Spanish, Apple Silicon)

```bash
python transcribe_mlx.py [FILE_OR_URL ...] [options]
```

| Flag                       | Description                                                       | Default   |
|----------------------------|-------------------------------------------------------------------|-----------|
| `FILE_OR_URL`              | One or more local files and/or URLs.                              | —         |
| `--output-dir`             | Where results go. One subfolder per input.                        | `output`  |
| `--language`               | Spoken language code (`es`, `en`, `pt`, …).                       | `es`      |
| `--initial-prompt`         | Decoder seed prompt with domain vocabulary.                       | env / generic Spanish prompt |
| `--initial-prompt-file`    | Read the seed prompt from a file (takes precedence).              | —         |
| `--diarize`                | Label speakers with pyannote (needs `HF_TOKEN` and `pip install pyannote.audio`, or `".[diarize]"`). | Off |
| `--num-speakers`, `--min-speakers`, `--max-speakers` | Speaker count hints, as in `main.py`. Need `--diarize`. | —  |
| `--urls`, `--cookies-from-browser`, `--cookies`, `--keep-media` | Same as in `main.py`.        | —         |

Prompt precedence: `--initial-prompt-file` → `--initial-prompt` → `WHISPER_INITIAL_PROMPT` → built-in generic Spanish prompt (used only when `--language es`).

```bash
python transcribe_mlx.py meeting.m4a --initial-prompt-file client_x.prompt.txt
python transcribe_mlx.py meeting.m4a --diarize --num-speakers 2
python speakers.py output/meeting/meeting.txt --names "Ana,Luis"   # then name them
python transcribe_mlx.py --urls urls.txt --cookies-from-browser chrome
```

Writes `<name>.txt`, `<name>.srt` and `<name>_segments.json` (plus `source.json` for URLs) to `<output-dir>/<name>/`. With `--diarize`, lines start with `SPEAKER_00:`, as in `main.py`.

---

## 🏷️ Usage — `speakers.py`

Name the speakers of a transcript you already have, without transcribing again. It rewrites the `.txt` and its sibling `.srt` and `.vtt` in place and saves `speakers.json` next to them. (`main.py --speaker-names` does the same on a re-run, thanks to the skip rules above.)

```bash
python speakers.py output/call/call.txt --names "Ana,Luis"              # in order of appearance
python speakers.py output/call/call.txt --names "SPEAKER_01=Luis"       # one explicit label
python speakers.py output/call/call.txt --names-file speakers.json
python speakers.py output/call/call.txt --guess                         # AI reads names from the conversation
```

Not sure who `SPEAKER_00` is? Open the `.txt`: the first label is the first voice in the recording. Only `SPEAKER_NN:` labels at the start of a line are replaced, so running it twice is safe.

---

## 🔎 Usage — `ask.py`

```bash
python ask.py "what did the client say about the budget?"
python ask.py "¿cuándo es la entrega?" --recording client_call     # one recording only
python ask.py "pricing" --search-only                              # matching passages, no AI
```

| Flag               | Description                                                     | Default  |
|--------------------|-----------------------------------------------------------------|----------|
| `--output-dir`     | Folder with your AudioBaked outputs.                            | `output` |
| `--recording`      | Only this recording (its folder name). With the AI, a recording up to about 60,000 characters (roughly an hour) is read whole, not searched. | all |
| `--top`            | How many passages to retrieve and give the AI.                  | `8`      |
| `--search-only`    | Print the matching passages without calling the AI.             | Off      |
| `--analysis-model` | Model for the answer.                                           | `o4-mini` |

It reads each `<name>/<name>.txt` (with timestamps and speaker names when `<name>_segments.json` and `speakers.json` are there). Without `OPENAI_API_KEY`, it prints the matching passages. Search is keyword-based: when a search-only query finds nothing, try the words people would have said.

With `--recording` and the AI, a recording that fits is sent whole, one numbered line per passage. So questions that don't share words with the answer ("what did Ana think?", "summarize the disagreements") still work, and each citation points at one line. Only the cited lines are listed. Longer recordings are searched as usual.

---

## 🩹 Usage — `clean_transcripts.py`

```bash
python clean_transcripts.py output/*/*.txt [--fixes transcript_fixes.json]
```

`transcript_fixes.json` (gitignored, project-specific) is a list of regex corrections, applied case-insensitively:

```json
[
  {"pattern": "\\bacme corp\\b", "replacement": "ACME Corp", "why": "client name"},
  {"pattern": "\\bsuper base\\b", "replacement": "Supabase", "why": "tool name"}
]
```

For each input it writes `<name>.clean.txt` and prints how many substitution sites were found. Without a fixes file it only reflows the text.

A typical Spanish workflow:

```bash
python transcribe_mlx.py meeting.m4a
python clean_transcripts.py output/meeting/meeting.txt
python main.py --analyze-transcript output/meeting/meeting.clean.txt
```

---

## 📦 Project Structure

```
AudioBaked/
├── audiobaked/              # The package (what pip install . installs)
│   ├── main.py              # Main CLI: WhisperX transcription, diarization, burn-in, GPT analysis
│   ├── audio.py             # --clean-audio: ffmpeg noise reduction + loudness normalization
│   ├── subtitles.py         # Readable .srt/.vtt cues, karaoke and styled .ass from word timings
│   ├── translate.py         # AI translation of timed segments (keeps timings and speakers)
│   ├── reels.py             # YouTube chapters and highlight clips (AI picks, ffmpeg cuts)
│   ├── audiogram.py         # Captioned waveform videos for audio without video
│   ├── analysis.py          # Transcript analysis, with chunking for long transcripts
│   ├── actions.py           # Action items as JSON/CSV (task, owner, due, priority)
│   ├── costs.py             # Token/cost estimates, --max-cost, usage report
│   ├── ask.py               # Ask questions across all transcripts (search + cited answers)
│   ├── speakers.py          # SPEAKER_00 -> real names (given, from a file, or guessed by the AI)
│   ├── speaker_stats.py     # Talk time, turns and longest monologue per speaker
│   ├── notify.py            # Webhook (Slack-compatible) when a recording finishes
│   ├── minutes.py           # Meeting minutes as a Word document (.docx), no dependencies
│   ├── webui.py             # Local drag-and-drop web UI on top of main.py (Flask)
│   ├── templates/           # The web UI page (index.html), the transcript editor (editor.html) and login.html
│   ├── editor.py            # Transcript editor backend: edits -> .txt/.srt/.vtt/speakers.json
│   ├── watch.py             # --watch: process new recordings in a folder
│   ├── prompts/             # Analysis presets (general, meeting, client-call, interview, podcast, lecture, reel)
│   ├── transcribe_mlx.py    # Spanish batch transcription on Apple Silicon (mlx-whisper large-v3)
│   ├── diarize.py           # pyannote diarization for transcribe_mlx.py --diarize
│   ├── clean_transcripts.py # Entity fixes + paragraph reflow for transcripts
│   └── downloader.py        # URL downloads via yt-dlp (temp + auto-delete, browser cookies)
├── main.py, webui.py, ask.py, speakers.py, clean_transcripts.py, transcribe_mlx.py
│                            # Launchers, so python main.py ... works from a checkout
├── pyproject.toml           # Package metadata, extras and the audiobaked commands
├── Dockerfile, docker-compose.yml, .dockerignore   # The Docker image
├── tests/                   # pytest suite (python -m pytest tests); tests/e2e runs the real pipeline
├── ci/tests.yml, ci/e2e.yml # GitHub Actions workflows: tests, and the real-pipeline smoke test (copy to .github/workflows/)
├── requirements-dev.txt     # What the tests need (no WhisperX/torch)
├── requirements.txt         # Python dependencies
└── README.md                # You are here
```

---

## 💡 Tips & Notes

- **GPU acceleration:** With a CUDA GPU and drivers, WhisperX runs much faster. On Apple Silicon, use `transcribe_mlx.py` for GPU speed.
- **Processing time:** Larger models are slower but more accurate. `--extract-audio` avoids decoding video during transcription.
- **Changing settings:** finished steps are skipped, so after changing `--model`, `--language`, speaker hints or `--preset`, add `--force` (or delete that output file) to redo the affected step. See [Re-runs and `--force`](#-re-runs-and---force).
- **Subtitles for vertical video:** `--max-line-chars 28` to `32` keeps lines inside a 9:16 frame; karaoke captions look best with one or two short lines.
- **Spreadsheets:** `<name>_actions.csv` and `<name>_speakers.csv` are UTF-8 with a BOM, so Excel shows accents correctly when you double-click them.
- **Long transcripts:** A chunked analysis makes one request per chunk plus one or more to combine them. Raise `--chunk-chars` for fewer, larger requests (o4-mini accepts far more than the default), or lower it for more detailed notes.
- **Windows paths:** Wrap paths with spaces in double quotes.
- **First run downloads:** WhisperX fetches the Whisper model (Hugging Face), an alignment model per language (PyTorch's servers or Hugging Face) and NLTK's `punkt_tab` sentence data. Behind a company HTTP proxy, recent NLTK refuses that last download; set `NLTK_ALLOW_PROXIED_URLOPEN=1` if you trust the proxy, or run `python -m nltk.downloader punkt_tab` once. The Docker image already includes it.

---

## 🗺️ Roadmap

Ideas to build one at a time. Tick an item when its PR merges. **Next up** is the suggested order; everything else can be picked in any order.

### ⏭️ Next up

1. [ ] **Voice library:** remember the voices you've named (pyannote embeddings, kept in `voices.json` on your machine) and label them automatically in new recordings ("Ana" instead of `SPEAKER_00`), with a confidence cut-off and the editor to correct mistakes.

### 🎙️ Transcription
- [ ] **Mixed languages:** better handling of recordings that switch between Spanish and English mid-conversation.
- [ ] **Live mode:** transcribe from the microphone in near real time, then process the full recording when it ends.
- [ ] **Faster CPU path:** an option to use `faster-whisper`/`whisper.cpp` directly on machines without a GPU.

### 📤 Exports & sharing
- [ ] **Minutes as PDF:** the same document as the DOCX minutes, as a PDF.
- [ ] **Send results by email:** the minutes or analysis by email when a job finishes.
- [ ] **Notion / Google Docs export** of transcripts and analyses.

### 🔎 Ask your recordings
- [ ] **Semantic search:** optional embeddings, so questions match passages that use different words.

### 🛡️ Web UI for a team
- [ ] **Two workers on a big GPU:** run more than one job at a time when memory allows.

<details>
<summary>✅ Done</summary>

- [x] Save the GPT analysis to a Markdown file.
- [x] Add `--analyze-transcript` to analyze existing files.
- [x] Accept URLs (Instagram, YouTube, TikTok, …) as input.
- [x] Make speaker diarization optional.
- [x] Add a command-line flag to specify the transcription language (`--language`).
- [x] Develop a simple web UI for drag-and-drop transcription (`webui.py`).
- [x] Chunked analysis of long transcripts (`--chunk-chars`).
- [x] Configurable analysis model (`--analysis-model`), organization from `OPENAI_ORG_ID`, OpenAI-compatible providers via `OPENAI_BASE_URL`.
- [x] Speaker count hints (`--num-speakers`, `--min-speakers`, `--max-speakers`).
- [x] Speaker names (`--speaker-names`, `--speaker-names-file`, `--guess-speaker-names`, `speakers.py`).
- [x] Prompt presets (`--preset`, `--prompt-file`, `audiobaked/prompts/`).
- [x] A pytest suite (`tests/`) with WhisperX and OpenAI stubbed.
- [x] CI workflow for the test suite (`ci/tests.yml`, Python 3.9 and 3.12).
- [x] Per-platform requirements: `mlx-whisper` only installs on Apple Silicon.
- [x] Structured action items (`--action-items` → JSON + CSV).
- [x] Skip finished work (re-runs reuse transcripts; `--force` to redo).
- [x] Vocabulary hints in `main.py` and the web UI (`--initial-prompt`, `--hotwords`).
- [x] Better subtitles: readable cues, `.vtt`, karaoke `.ass` (`--karaoke`).
- [x] Subtitle styling (`--subtitle-style`, vertical 9:16 preset, font/colour/position).
- [x] Translation (`--translate`, `--burn-language`).
- [x] YouTube chapters (`--chapters`).
- [x] Highlight clips (`--clips`, `--clip-vertical`).
- [x] Cost estimate (`--estimate`, `--max-cost`, usage report).
- [x] Ask your recordings (`ask.py`, web UI).
- [x] Installable package (`pyproject.toml`, `audiobaked` commands, shared `format_time`).
- [x] Docker image (`Dockerfile`, `docker-compose.yml`).
- [x] Audio cleanup (`--clean-audio`, web UI checkbox).
- [x] Diarization for `transcribe_mlx.py` (`--diarize`).
- [x] Live logs in the web UI.
- [x] Persistent job list (`.audiobaked-jobs.json`).
- [x] Transcript editor (`/edit`, with audio playback).
- [x] Editor: split, join and find & replace (with `transcript_fixes.json`).
- [x] Editor: highlight low-confidence words.
- [x] Watch-folder mode (`--watch`).
- [x] End-to-end smoke test (`tests/e2e`, `ci/e2e.yml`).
- [x] Cancel a job from the web UI.
- [x] Step progress bar in the web UI.
- [x] Access token for the web UI (`AUDIOBAKED_TOKEN`).
- [x] Speaker stats (`<name>_speakers.csv`, analysis, editor).
- [x] Ask one recording: whole-recording answers, and an *Ask* box in the editor that plays each citation.
- [x] Notify when a job finishes (`AUDIOBAKED_WEBHOOK_URL`, Slack-compatible).
- [x] Meeting minutes as DOCX (`--minutes`, web UI checkbox).
- [x] Audiograms (`--audiogram best|all|START-END`, square, 9:16 or 16:9, web UI).

</details>

---

## 🧙 About the Name

**AudioBaked**: Because your audio gets processed, toasted, analyzed, and served—ready to go. ✌️

---

## 📜 License

This project is licensed under the MIT License. Feel free to fork, bake, and remix it.

---

## 👋 Author

Built by Andrés Suárez, independent consultant and Forward Deployed Engineer in Cali, Colombia. More at [andressuarez.dev](https://www.andressuarez.dev), including how I put AI to work in production.
