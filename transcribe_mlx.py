"""Batch transcription tuned for Latin American Spanish meetings.

Spanish is the default; pass --language (e.g. en, pt) for other languages.

Runs Whisper large-v3 on Apple Silicon via mlx-whisper (uses the GPU, unlike
WhisperX which is CPU-only on macOS). Writes a plain .txt and an .srt per input.

Domain vocabulary / register hints are project-specific and are NOT stored in
this repo. Provide them at runtime with one of:

    * env var  WHISPER_INITIAL_PROMPT  (e.g. in a local .env file)
    * CLI flag --initial-prompt "..."
    * CLI flag --initial-prompt-file path/to/prompt.txt

Usage:
    python transcribe_mlx.py <audio_or_video_or_url> [<more> ...] --output-dir output
    python transcribe_mlx.py --urls urls.txt --cookies-from-browser chrome

URLs are downloaded (audio only) to a temp folder with yt-dlp and deleted after
transcription.
"""
import argparse
import json
import os

import mlx_whisper
from dotenv import load_dotenv
from rich.console import Console

from downloader import add_download_args, collect_inputs, downloaded, is_url

load_dotenv()

console = Console()

MODEL = "mlx-community/whisper-large-v3-mlx"

# Generic fallback. Seed real domain terms via WHISPER_INITIAL_PROMPT / --initial-prompt.
DEFAULT_INITIAL_PROMPT = (
    "Transcripción de una reunión de trabajo en español latinoamericano, "
    "con puntuación y acentos correctos."
)


def resolve_initial_prompt(args):
    if args.initial_prompt_file:
        with open(args.initial_prompt_file, encoding="utf-8") as f:
            return f.read().strip()
    if args.initial_prompt:
        return args.initial_prompt
    # The built-in fallback is Spanish; don't seed other languages with it.
    default = DEFAULT_INITIAL_PROMPT if args.language == "es" else None
    return os.getenv("WHISPER_INITIAL_PROMPT", default)


def build_decode_kwargs(initial_prompt, language="es"):
    return dict(
        language=language,
        task="transcribe",
        initial_prompt=initial_prompt,
        condition_on_previous_text=False,      # stops accent-driven repetition loops
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        logprob_threshold=-1.0,
        word_timestamps=False,
    )


def format_time(seconds):
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hrs:02}:{mins:02}:{secs:02},{millis:03}"


def transcribe(path, output_dir, decode_kwargs):
    basename = os.path.splitext(os.path.basename(path))[0]
    exec_dir = os.path.join(output_dir, basename)
    os.makedirs(exec_dir, exist_ok=True)

    console.print(f"🎤 [bold cyan]{basename}[/bold cyan] — large-v3 (mlx, {decode_kwargs['language']})...")
    result = mlx_whisper.transcribe(
        path, path_or_hf_repo=MODEL, verbose=False, **decode_kwargs
    )

    txt_path = os.path.join(exec_dir, f"{basename}.txt")
    srt_path = os.path.join(exec_dir, f"{basename}.srt")
    with open(txt_path, "w", encoding="utf-8") as txt, open(srt_path, "w", encoding="utf-8") as srt:
        for i, seg in enumerate(result["segments"], 1):
            text = seg["text"].strip()
            txt.write(text + "\n")
            srt.write(f"{i}\n{format_time(seg['start'])} --> {format_time(seg['end'])}\n{text}\n\n")

    console.print(f"✅ [green]{txt_path}[/green]")
    return txt_path


def transcribe_url(url, args, decode_kwargs):
    """Download audio to a temp folder, transcribe it, then delete the audio."""
    with downloaded(
        url,
        audio_only=True,
        cookies_from_browser=args.cookies_from_browser,
        cookies_file=args.cookies,
        keep_dir=args.keep_media,
    ) as (media_path, meta):
        txt_path = transcribe(media_path, args.output_dir, decode_kwargs)
    with open(os.path.join(os.path.dirname(txt_path), "source.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return txt_path


def main():
    parser = argparse.ArgumentParser(description="Latin American Spanish batch transcription (mlx-whisper large-v3)")
    parser.add_argument("files", nargs="*", help="audio/video files or URLs (Instagram, YouTube, TikTok...)")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--language", default="es",
                        help="spoken language code, e.g. es, en, pt (default: es)")
    parser.add_argument("--initial-prompt", help="decoder seed prompt with domain vocabulary")
    parser.add_argument("--initial-prompt-file", help="file to read the seed prompt from")
    add_download_args(parser)
    args = parser.parse_args()

    inputs = collect_inputs(args.files, args.urls)
    if not inputs:
        parser.error("provide at least one file or URL, or --urls")

    decode_kwargs = build_decode_kwargs(resolve_initial_prompt(args), args.language)

    for item in inputs:
        if is_url(item):
            try:
                transcribe_url(item, args, decode_kwargs)
            except Exception as e:  # keep going with the rest of the batch
                console.print(f"❌ [red]failed:[/red] {item}\n   {e}")
            continue
        if not os.path.isfile(item):
            console.print(f"❌ [red]not found:[/red] {item}")
            continue
        transcribe(item, args.output_dir, decode_kwargs)


if __name__ == "__main__":
    main()
