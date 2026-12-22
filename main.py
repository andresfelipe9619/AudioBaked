import os
import argparse
import json
import subprocess
import whisperx
import gc
import torch

from rich.console import Console
from dotenv import load_dotenv

from openai import OpenAI

import actions as actions_lib
import analysis as analysis_lib
import speakers as speakers_lib
import subtitles as subtitles_lib
from downloader import add_download_args, collect_inputs, downloaded, is_url

load_dotenv()

# === RICH CONSOLE INITIALIZATION ===
console = Console()

# === ENVIRONMENT CONFIG ===
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

_client = None


def get_client():
    # The SDK also reads OPENAI_ORG_ID, OPENAI_PROJECT_ID and OPENAI_BASE_URL from the
    # environment, so an organization or an OpenAI-compatible server needs no code here.
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


def extract_audio(video_path, output_dir):
    basename = os.path.splitext(os.path.basename(video_path))[0]
    audio_path = os.path.join(output_dir, f"{basename}.mp3")

    console.print(f"🎧 [bold cyan]Extracting audio using ffmpeg...[/bold cyan]")
    subprocess.run([
        "ffmpeg",
        "-i", video_path,
        "-q:a", "0",
        "-map", "a",
        audio_path,
        "-y"
    ], check=True)

    console.print(f"✅ [bold green]Audio saved to:[/bold green] {audio_path}")
    return audio_path


def load_diarization_pipeline(device):
    # Imported explicitly: whisperx only loads its diarize module on demand.
    from whisperx.diarize import DiarizationPipeline
    try:
        return DiarizationPipeline(token=HF_TOKEN, device=device)
    except TypeError:  # WhisperX releases before the pyannote 4 upgrade
        return DiarizationPipeline(use_auth_token=HF_TOKEN, device=device)


def speaker_hints(args):
    """--num/--min/--max-speakers as DiarizationPipeline keyword arguments."""
    hints = {
        "num_speakers": getattr(args, "num_speakers", None),
        "min_speakers": getattr(args, "min_speakers", None),
        "max_speakers": getattr(args, "max_speakers", None),
    }
    return {k: v for k, v in hints.items() if v}


def vocabulary_options(args):
    """WhisperX asr_options for names and jargon: initial_prompt and hotwords.

    Prompt precedence: --initial-prompt-file, --initial-prompt, WHISPER_INITIAL_PROMPT."""
    prompt = None
    if getattr(args, "initial_prompt_file", None):
        with open(args.initial_prompt_file, encoding="utf-8") as f:
            prompt = f.read().strip()
    prompt = prompt or getattr(args, "initial_prompt", None) or os.getenv("WHISPER_INITIAL_PROMPT")
    hotwords = getattr(args, "hotwords", None) or os.getenv("WHISPER_HOTWORDS")
    options = {}
    if prompt and prompt.strip():
        options["initial_prompt"] = prompt.strip()
    if hotwords and hotwords.strip():
        options["hotwords"] = hotwords.strip()
    return options


def subtitle_options(args):
    return {
        "max_chars": getattr(args, "max_line_chars", None) or subtitles_lib.DEFAULT_MAX_CHARS,
        "max_lines": getattr(args, "max_lines", None) or subtitles_lib.DEFAULT_MAX_LINES,
        "karaoke": bool(getattr(args, "karaoke", False)),
    }


def write_subtitles(segments, base_path, options=None):
    options = options or subtitle_options(None)
    cues = subtitles_lib.build_cues(segments, options["max_chars"], options["max_lines"])
    return subtitles_lib.write_all(cues, base_path, karaoke=options["karaoke"])


def transcribe(file_path, model_size, output_dir, language=None, speaker_count=None, asr_options=None,
               sub_options=None):
    lang_label = language or "auto-detect"
    console.print(f"🎤 [bold cyan]Transcribing with WhisperX ({model_size}, language: {lang_label})...[/bold cyan]")

    if not HF_TOKEN:
        console.print("""
        [bold yellow]Warning: Hugging Face token not found.[/bold yellow]

        Speaker diarization will be skipped (all lines labelled SPEAKER_UNKNOWN).

        1.  Visit [link=https://hf.co/settings/tokens]https://hf.co/settings/tokens[/link] to create an access token.
        2.  Accept the user conditions for the model at [link=https://hf.co/pyannote/speaker-diarization-community-1]https://hf.co/pyannote/speaker-diarization-community-1[/link].
        3.  Create a file named `.env` in the same directory as `main.py` and add the following line:
            HF_TOKEN='your_token_here'
        """)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if torch.cuda.is_available() else "int8"
    
    # 1. Transcribe with original whisper (batched)
    # Passing a language skips detection (faster, and avoids misdetection on short clips).
    if asr_options:
        console.print(f"📚 [dim]Vocabulary hints:[/dim] {', '.join(asr_options)}")
    model = whisperx.load_model(model_size, device, compute_type=compute_type, language=language,
                                asr_options=asr_options or None)
    audio = whisperx.load_audio(file_path)
    result = model.transcribe(audio, batch_size=16, language=language)
    if not language:
        console.print(f"🌐 [dim]Detected language:[/dim] {result['language']}")
    
    # Clean up model
    gc.collect()
    torch.cuda.empty_cache()
    del model

    # 2. Align whisper output
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

    # Clean up model_a
    gc.collect()
    torch.cuda.empty_cache()
    del model_a

    # 3. Assign speaker labels
    if HF_TOKEN:
        diarize_model = load_diarization_pipeline(device)
        if speaker_count:
            console.print(f"🗣️ [dim]Speaker hints:[/dim] {speaker_count}")
        diarize_segments = diarize_model(audio, **(speaker_count or {}))
        result = whisperx.assign_word_speakers(diarize_segments, result)

    basename = os.path.splitext(os.path.basename(file_path))[0]
    base_path = os.path.join(output_dir, basename)
    txt_path = base_path + ".txt"

    segments = [s for s in result["segments"] if str(s.get("text", "")).strip()]
    lines = [f"{s.get('speaker', 'SPEAKER_UNKNOWN')}: {s['text'].strip()}" for s in segments]
    with open(txt_path, "w", encoding="utf-8") as txt_file:
        txt_file.write("".join(f"{line}\n" for line in lines))
    subtitles_lib.save_segments(segments, base_path + "_segments.json")
    subs = write_subtitles(segments, base_path, sub_options)

    console.print(f"✅ [bold green]Transcript saved to {txt_path}, {subs['srt']} and {subs['vtt']}"
                  + (f" (karaoke: {subs['ass']})" if "ass" in subs else "") + "[/bold green]")
    return subs["srt"], txt_path, "\n".join(lines), basename


format_time = subtitles_lib.format_srt_time  # kept for older imports


def video_size(path):
    """(width, height) of a video, or (1920, 1080) if ffprobe can't tell."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
             "-of", "csv=p=0:s=x", path], capture_output=True, text=True, check=True).stdout.strip()
        width, height = (int(x) for x in out.splitlines()[0].split("x")[:2])
        return width, height
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return 1920, 1080


def subtitle_style(args):
    size = getattr(args, "font_size", None)
    return subtitles_lib.resolve_style(
        getattr(args, "subtitle_style", None) or os.getenv("AUDIOBAKED_SUBTITLE_STYLE") or "default",
        font=getattr(args, "font", None),
        size=size / 1080 if size else None,
        color=getattr(args, "subtitle_color", None),
        highlight=getattr(args, "highlight_color", None),
        position=getattr(args, "subtitle_position", None),
        labels=getattr(args, "speaker_labels", None),
    )


def styled_cues(paths, execution_dir, args, style):
    """Cues for burning, from the saved segments, with speaker names applied."""
    segments = subtitles_lib.load_segments(paths["segments"])
    cues = subtitles_lib.build_cues(segments, getattr(args, "max_line_chars", None) or style["max_chars"],
                                    getattr(args, "max_lines", None) or subtitles_lib.DEFAULT_MAX_LINES)
    names_path = os.path.join(execution_dir, "speakers.json")
    if os.path.isfile(names_path):
        cues = subtitles_lib.rename_speakers(cues, speakers_lib.load_names_file(names_path))
    return cues


def burn_styled(video_path, paths, execution_dir, args):
    """Burn subtitles in the chosen style. Falls back to the plain .srt/.ass for older runs."""
    if not os.path.isfile(paths["segments"]):
        karaoke = getattr(args, "karaoke", False) and os.path.isfile(paths["ass"])
        return burn_subtitles(video_path, paths["ass"] if karaoke else paths["srt"], execution_dir)
    style = subtitle_style(args)
    ass = subtitles_lib.to_ass(styled_cues(paths, execution_dir, args, style), style, video_size(video_path),
                               karaoke=bool(getattr(args, "karaoke", False)), labels=style["labels"])
    with open(paths["burn_ass"], "w", encoding="utf-8") as f:
        f.write(ass)
    return burn_subtitles(video_path, paths["burn_ass"], execution_dir)


def burn_subtitles(video_path, srt_path, output_dir=None):
    basename = os.path.splitext(os.path.basename(video_path))[0]
    output_file = f"{basename}_subtitled.mp4"
    output_path = os.path.join(output_dir, output_file) if output_dir else output_file

    console.print("🔥 [bold orange3]Burning subtitles with ffmpeg...[/bold orange3]")
    subprocess.run([
        # -y: overwrite an earlier render (without it ffmpeg waits for an answer we never see)
        "ffmpeg", "-y", "-i", video_path, "-vf", f"subtitles={subtitles_lib.ffmpeg_filter_path(srt_path)}",
        "-c:a", "copy", output_path
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    console.print(f"🎬 [bold green]Final video:[/bold green] {output_path}")
    return output_path


def analyze_transcript(text, basename, output_dir, options=None):
    """options: the CLI args (or any object with analysis_model, chunk_chars, preset, prompt_file)."""
    if not OPENAI_API_KEY:
        console.print("⚠️ [bold yellow]OPENAI_API_KEY not set. Skipping analysis.[/bold yellow]")
        return

    model = getattr(options, "analysis_model", None) or analysis_lib.default_model()
    system_prompt, prompt_source = analysis_lib.resolve_system_prompt(
        getattr(options, "preset", None), getattr(options, "prompt_file", None))
    where = os.getenv("OPENAI_BASE_URL") or "OpenAI"
    console.print(f"🤖 [bold cyan]Sending transcript to {where} for analysis "
                  f"({model}, {prompt_source})...[/bold cyan]")

    analysis, notes = analysis_lib.analyze(
        text,
        client=get_client(),
        model=model,
        system_prompt=system_prompt,
        chunk_chars=getattr(options, "chunk_chars", None),
        log=lambda msg: console.print(f"   [dim]{msg}[/dim]"),
    )

    console.print("🧠 [bold magenta]Analysis Result:[/bold magenta]")
    console.print(f"[dim]{'-' * 40}[/dim]")
    console.print(analysis)
    console.print(f"[dim]{'-' * 40}[/dim]")

    # Save to markdown file
    report_path = os.path.join(output_dir, f"{basename}_analysis.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(analysis)

    console.print(f"💾 [bold green]Analysis saved to:[/bold green] {report_path}")

    if notes:  # long transcript: keep the per-chunk notes the report was built from
        notes_path = os.path.join(output_dir, f"{basename}_analysis_notes.md")
        with open(notes_path, "w", encoding="utf-8") as f:
            f.write(notes)
        console.print(f"🗒️ [green]Chunk notes saved to:[/green] {notes_path}")


def extract_action_items(text, basename, output_dir, options=None):
    """Write <name>_actions.json and <name>_actions.csv. Returns the items, or None if skipped."""
    if not OPENAI_API_KEY:
        console.print("⚠️ [bold yellow]OPENAI_API_KEY not set. Skipping action items.[/bold yellow]")
        return None
    model = getattr(options, "analysis_model", None) or analysis_lib.default_model()
    console.print(f"✅ [bold cyan]Extracting action items ({model})...[/bold cyan]")
    items = actions_lib.extract(
        text, get_client(), model, getattr(options, "chunk_chars", None),
        log=lambda msg: console.print(f"   [dim]{msg}[/dim]"),
    )
    json_path = actions_lib.write_json(items, os.path.join(output_dir, f"{basename}_actions.json"))
    csv_path = actions_lib.write_csv(items, os.path.join(output_dir, f"{basename}_actions.csv"))
    for item in items:
        extra = " · ".join(x for x in (item["owner"], item["due"]) if x)
        console.print(f"   ☐ {item['task']}" + (f" [dim]({extra})[/dim]" if extra else ""))
    console.print(f"💾 [bold green]{len(items)} action item(s) saved to:[/bold green] {json_path} and {csv_path}")
    return items


def save_source_metadata(meta, output_dir):
    path = os.path.join(output_dir, "source.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return path


def name_speakers(transcript, files, output_dir, args):
    """Apply --speaker-names / --speaker-names-file / --guess-speaker-names. Returns the renamed transcript."""
    names = getattr(args, "speaker_names", None)
    names_file = getattr(args, "speaker_names_file", None)
    guess = getattr(args, "guess_speaker_names", False)
    if not (names or names_file or guess):
        return transcript
    client = get_client() if guess and OPENAI_API_KEY else None
    mapping = speakers_lib.resolve(
        transcript, names, names_file, guess, client, getattr(args, "analysis_model", None),
        log=lambda msg: console.print(f"   [dim]{msg}[/dim]"),
    )
    if not mapping:
        return transcript
    speakers_lib.rename_files(files, mapping)
    speakers_lib.save_mapping(mapping, output_dir)
    console.print("🏷️ [green]Speakers:[/green] " + ", ".join(f"{k} → {v}" for k, v in mapping.items()))
    return speakers_lib.apply_names(transcript, mapping)


def output_paths(execution_dir, basename):
    def path(suffix):
        return os.path.join(execution_dir, basename + suffix)

    return {
        "txt": path(".txt"),
        "srt": path(".srt"),
        "vtt": path(".vtt"),
        "ass": path(".ass"),
        "segments": path("_segments.json"),
        "burn_ass": path("_burn.ass"),
        "video": path("_subtitled.mp4"),
        "analysis": path("_analysis.md"),
        "actions": path("_actions.json"),
    }


def already_done(path, args):
    """True when an output exists and --force wasn't given."""
    return os.path.isfile(path) and not getattr(args, "force", False)


def wants_burn(args):
    return bool(args.burn) and not args.export_only and not args.extract_audio


def finish(execution_dir, basename, transcript, args, video_path=None):
    """Everything after transcription: speaker names, burn-in, analysis, action items."""
    paths = output_paths(execution_dir, basename)
    named = [p for p in (paths["txt"], paths["srt"], paths["vtt"]) if os.path.isfile(p)]
    transcript = name_speakers(transcript, named, execution_dir, args)

    if args.export_only:
        console.print("🗃️ [yellow]Export-only mode enabled. Skipping video rendering.[/yellow]")
    elif wants_burn(args):
        if already_done(paths["video"], args):
            skipped(paths["video"])
        elif video_path:
            burn_styled(video_path, paths, execution_dir, args)

    if args.analyze:
        if already_done(paths["analysis"], args):
            skipped(paths["analysis"])
        else:
            analyze_transcript(transcript, basename, execution_dir, args)
    if getattr(args, "action_items", False):
        if already_done(paths["actions"], args):
            skipped(paths["actions"])
        else:
            extract_action_items(transcript, basename, execution_dir, args)
    return execution_dir


def skipped(path):
    console.print(f"⏭️  [dim]Already done, skipping:[/dim] {path} [dim](--force to redo)[/dim]")


def read_transcript(txt_path):
    with open(txt_path, encoding="utf-8") as f:
        return f.read().rstrip("\n")


def process_file(input_path, args, source_video=None):
    """Run the transcription pipeline on a local file. Returns the execution dir."""
    basename = os.path.splitext(os.path.basename(input_path))[0]
    execution_dir = os.path.join(args.output_dir, basename)
    os.makedirs(execution_dir, exist_ok=True)
    paths = output_paths(execution_dir, basename)

    if already_done(paths["txt"], args) and os.path.isfile(paths["srt"]):
        skipped(paths["txt"])
        transcript = read_transcript(paths["txt"])
        fill_missing_subtitles(paths, execution_dir, args)
    else:
        audio_path = extract_audio(input_path, execution_dir) if args.extract_audio else input_path
        _, _, transcript, _ = transcribe(audio_path, args.model, execution_dir, args.language,
                                         speaker_hints(args), vocabulary_options(args), subtitle_options(args))

    return finish(execution_dir, basename, transcript, args, source_video or input_path)


def fill_missing_subtitles(paths, execution_dir, args):
    """On a re-run, write subtitle files the first run didn't make (.vtt, karaoke .ass)
    from the saved segments, keeping speaker names given earlier."""
    wanted = ["vtt"] + (["ass"] if getattr(args, "karaoke", False) else [])
    if all(os.path.isfile(paths[k]) for k in wanted) or not os.path.isfile(paths["segments"]):
        return
    tmp_base = paths["txt"][:-len(".txt")] + ".regen"
    made = write_subtitles(subtitles_lib.load_segments(paths["segments"]), tmp_base, subtitle_options(args))
    names_path = os.path.join(execution_dir, "speakers.json")
    mapping = speakers_lib.load_names_file(names_path) if os.path.isfile(names_path) else {}
    for kind, tmp in made.items():
        if kind in wanted and not os.path.isfile(paths[kind]):
            os.replace(tmp, paths[kind])
            if mapping:
                speakers_lib.rename_files([paths[kind]], mapping)
            console.print(f"📝 [green]Subtitles added:[/green] {paths[kind]}")
        elif os.path.exists(tmp):
            os.remove(tmp)


def find_previous_run(url, output_dir):
    """The output folder of an earlier run on this URL (from its source.json), if any."""
    if not os.path.isdir(output_dir):
        return None
    for name in sorted(os.listdir(output_dir)):
        source = os.path.join(output_dir, name, "source.json")
        try:
            with open(source, encoding="utf-8") as f:
                if json.load(f).get("url") == url:
                    return os.path.join(output_dir, name)
        except (OSError, ValueError, AttributeError):
            continue
    return None


def process_url(url, args):
    """Download a URL to a temp folder, process it, then delete the downloaded media."""
    previous = None if getattr(args, "force", False) else find_previous_run(url, args.output_dir)
    if previous:
        basename = os.path.basename(previous)
        paths = output_paths(previous, basename)
        burn_pending = wants_burn(args) and not os.path.isfile(paths["video"])
        if os.path.isfile(paths["txt"]) and os.path.isfile(paths["srt"]) and not burn_pending:
            console.print(f"⏭️  [dim]Already transcribed:[/dim] {url} → {previous} [dim](no download needed)[/dim]")
            fill_missing_subtitles(paths, previous, args)
            return finish(previous, basename, read_transcript(paths["txt"]), args)

    # Burning subtitles needs the video; everything else only needs the audio.
    audio_only = not (args.burn and not args.export_only)
    with downloaded(
        url,
        audio_only=audio_only,
        cookies_from_browser=args.cookies_from_browser,
        cookies_file=args.cookies,
        keep_dir=args.keep_media,
    ) as (media_path, meta):
        # Audio-only downloads are already audio: no ffmpeg extraction needed.
        saved_extract = args.extract_audio
        if audio_only:
            args.extract_audio = False
        try:
            execution_dir = process_file(media_path, args)
        finally:
            args.extract_audio = saved_extract
        save_source_metadata(meta, execution_dir)
    return execution_dir


def main():
    parser = argparse.ArgumentParser(description="🍃 AudioBaked: Transcribe, burn, and analyze audio & video files or URLs.")

    parser.add_argument("file", nargs='*', default=None,
                        help="Path(s) to video/audio files, or URLs (Instagram, YouTube, TikTok...)")
    parser.add_argument("--extract-audio", action="store_true", help="Extract audio from video before processing")
    parser.add_argument("--burn", action="store_true", help="Burn subtitles into the video")
    parser.add_argument("--export-only", action="store_true", help="Only export the transcript (.srt and .txt)")
    parser.add_argument("--analyze", action="store_true", help="Send transcript to OpenAI for analysis")
    parser.add_argument("--action-items", action="store_true",
                        help="Extract action items (task, owner, due date) to <name>_actions.json and .csv")
    parser.add_argument("--model", default="medium", help="Whisper model size (tiny, base, small, medium, large)")
    parser.add_argument("--language", default=os.getenv("AUDIOBAKED_LANGUAGE"),
                        help="Spoken language code, e.g. en, es, pt (default: auto-detect; env: AUDIOBAKED_LANGUAGE)")
    parser.add_argument("--output-dir", default="output", help="Directory for output files")
    parser.add_argument("--force", action="store_true",
                        help="Redo every step even if its output already exists (default: skip finished work)")
    subs = parser.add_argument_group("Subtitles")
    subs.add_argument("--max-line-chars", type=int, metavar="N",
                      help=f"Characters per subtitle line (default {subtitles_lib.DEFAULT_MAX_CHARS}; ~32 for vertical reels)")
    subs.add_argument("--max-lines", type=int, metavar="N",
                      help=f"Lines per subtitle (default {subtitles_lib.DEFAULT_MAX_LINES})")
    subs.add_argument("--karaoke", action="store_true",
                      help="Also write <name>.ass with word-by-word highlighting; --burn then uses it")
    style = parser.add_argument_group("Subtitle style (for --burn)")
    style.add_argument("--subtitle-style", choices=list(subtitles_lib.STYLES),
                       help="Preset: default, vertical (9:16 reels: big, uppercase, no labels), boxed, minimal "
                            "(env: AUDIOBAKED_SUBTITLE_STYLE)")
    style.add_argument("--font", help="Font name, e.g. 'Montserrat' (must be installed)")
    style.add_argument("--font-size", type=int, metavar="PX", help="Font size in pixels at 1080p (scaled to the video)")
    style.add_argument("--subtitle-color", metavar="#RRGGBB", help="Text colour")
    style.add_argument("--highlight-color", metavar="#RRGGBB", help="Karaoke highlight colour")
    style.add_argument("--subtitle-position", choices=list(subtitles_lib.POSITIONS), help="Where the text sits")
    style.add_argument("--speaker-labels", action=argparse.BooleanOptionalAction, default=None,
                       help="Show speaker names in burned subtitles (default: per style)")
    vocab = parser.add_argument_group("Vocabulary hints (names, jargon, spelling)")
    vocab.add_argument("--initial-prompt", metavar="TEXT",
                       help="Text that primes Whisper with your names and terms (env: WHISPER_INITIAL_PROMPT)")
    vocab.add_argument("--initial-prompt-file", metavar="FILE", help="Read the initial prompt from a file")
    vocab.add_argument("--hotwords", metavar="WORDS",
                       help="Words to favour while decoding, e.g. 'Supabase, Next.js, Bogotá' (env: WHISPER_HOTWORDS)")
    speakers = parser.add_argument_group("Speaker diarization (needs HF_TOKEN)")
    speakers.add_argument("--num-speakers", type=int, metavar="N", help="Exact number of speakers, if known")
    speakers.add_argument("--min-speakers", type=int, metavar="N", help="At least N speakers")
    speakers.add_argument("--max-speakers", type=int, metavar="N", help="At most N speakers")
    speakers.add_argument("--speaker-names", metavar="NAMES",
                          help="'Ana,Luis' in order of appearance, or 'SPEAKER_01=Luis,SPEAKER_00=Ana'")
    speakers.add_argument("--speaker-names-file", metavar="JSON", help="JSON file mapping labels to names")
    speakers.add_argument("--guess-speaker-names", action="store_true",
                          help="Let the AI model find names in the conversation (needs OPENAI_API_KEY)")
    parser.add_argument("--analyze-transcript", help="Path to an existing transcript (.txt) file to analyze directly")
    parser.add_argument("--preset", default=None,
                        help="Analysis prompt preset: " + ", ".join(analysis_lib.list_presets())
                             + " (default: OPENAI_SYSTEM_PROMPT, else AUDIOBAKED_PRESET, else general)")
    parser.add_argument("--prompt-file", default=None, help="Use the analysis instructions in this file")
    parser.add_argument("--list-presets", action="store_true", help="Show the analysis presets and exit")
    parser.add_argument("--analysis-model", default=None,
                        help=f"Model for --analyze (default: {analysis_lib.DEFAULT_MODEL}; "
                             "env: AUDIOBAKED_ANALYSIS_MODEL)")
    parser.add_argument("--chunk-chars", type=int, default=None,
                        help="Analyze long transcripts in chunks of about this many characters "
                             f"(default: {analysis_lib.DEFAULT_CHUNK_CHARS}; env: AUDIOBAKED_CHUNK_CHARS)")
    add_download_args(parser)

    args = parser.parse_args()

    if args.list_presets:
        for name in analysis_lib.list_presets():
            first_line = analysis_lib.load_preset(name).splitlines()[0]
            console.print(f"[bold]{name:12}[/bold] {first_line}")
        return
    try:  # catch a bad preset or prompt file before a long transcription
        analysis_lib.resolve_system_prompt(args.preset, args.prompt_file)
    except (ValueError, OSError) as e:
        parser.error(str(e))

    for name in ("num_speakers", "min_speakers", "max_speakers"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.min_speakers and args.max_speakers and args.min_speakers > args.max_speakers:
        parser.error("--min-speakers cannot be greater than --max-speakers")
    if args.max_line_chars is not None and not 10 <= args.max_line_chars <= 200:
        parser.error("--max-line-chars must be between 10 and 200")
    if args.max_lines is not None and not 1 <= args.max_lines <= 5:
        parser.error("--max-lines must be between 1 and 5")
    if args.font_size is not None and not 8 <= args.font_size <= 300:
        parser.error("--font-size must be between 8 and 300")
    try:
        subtitle_style(args)
    except ValueError as e:
        parser.error(str(e))
    try:
        vocabulary_options(args)
    except OSError as e:
        parser.error(f"--initial-prompt-file: {e}")
    try:  # check names up front, not after a long transcription
        speakers_lib.parse_names(args.speaker_names, [])
        if args.speaker_names_file:
            speakers_lib.load_names_file(args.speaker_names_file)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    if speaker_hints(args) and not HF_TOKEN:
        console.print("⚠️ [yellow]Speaker hints are ignored without HF_TOKEN (no diarization).[/yellow]")

    if args.analyze_transcript:
        if not os.path.isfile(args.analyze_transcript):
            console.print(f"❌ [red]File not found:[/red] {args.analyze_transcript}")
            return

        with open(args.analyze_transcript, "r", encoding="utf-8") as f:
            transcript_text = f.read()

        basename = os.path.splitext(os.path.basename(args.analyze_transcript))[0]
        output_dir = os.path.dirname(args.analyze_transcript)
        analyze_transcript(transcript_text, basename, output_dir, args)
        if args.action_items:
            extract_action_items(transcript_text, basename, output_dir, args)
        return

    inputs = collect_inputs(args.file, args.urls)
    if not inputs:
        parser.print_help()
        console.print("\n❌ [red]Error:[/red] Provide a file path, a URL, --urls, or use the --analyze-transcript option.")
        return

    failures = []
    for i, item in enumerate(inputs, 1):
        if len(inputs) > 1:
            console.rule(f"[bold]{i}/{len(inputs)}[/bold] {item}")
        try:
            if is_url(item):
                process_url(item, args)
            elif os.path.isfile(item):
                process_file(item, args)
            else:
                raise FileNotFoundError(f"File not found: {item}")
        except Exception as e:  # keep going with the rest of the batch
            failures.append((item, str(e)))
            console.print(f"❌ [red]Failed:[/red] {item}\n   {e}")

    if failures:
        console.print(f"\n⚠️ [bold yellow]{len(failures)} of {len(inputs)} item(s) failed.[/bold yellow]")
        if any(is_url(item) for item, _ in failures) and not (args.cookies_from_browser or args.cookies):
            console.print("💡 Login-gated sites (e.g. Instagram) usually need [bold]--cookies-from-browser chrome[/bold].")


if __name__ == "__main__":
    main()