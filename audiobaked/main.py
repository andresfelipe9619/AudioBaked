import os
import argparse
import contextlib
import json
import subprocess
import gc
import time

from rich.console import Console
from dotenv import load_dotenv

from openai import OpenAI

from audiobaked import __version__
from audiobaked import actions as actions_lib
from audiobaked import audiogram as audiogram_lib
from audiobaked import audio as audio_lib
from audiobaked import analysis as analysis_lib
from audiobaked import costs as costs_lib
from audiobaked import minutes as minutes_lib
from audiobaked import notify as notify_lib
from audiobaked import reels as reels_lib
from audiobaked import translate as translate_lib
from audiobaked import watch as watch_lib
from audiobaked import speakers as speakers_lib
from audiobaked import speaker_stats as speaker_stats_lib
from audiobaked import subtitles as subtitles_lib
from audiobaked.downloader import add_download_args, collect_inputs, downloaded, is_url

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

    import torch  # heavy: imported only when transcribing
    import whisperx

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
    console.print("🧭 [cyan]Aligning word timings...[/cyan]")
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

    # Clean up model_a
    gc.collect()
    torch.cuda.empty_cache()
    del model_a

    # 3. Assign speaker labels
    if HF_TOKEN:
        console.print("🗣️ [cyan]Finding who speaks when...[/cyan]")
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




def has_video(path):
    """True if the file has a real video stream (not just cover art)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
             "stream=codec_type:stream_disposition=attached_pic", "-of", "csv=p=0", path],
            capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    return any(line.startswith("video") and not line.endswith(",1") for line in out.splitlines())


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
    lang = getattr(args, "burn_language", None)
    if lang:  # burn a translation made with --translate
        paths = dict(paths, segments=translated_paths(paths, lang)["segments"])
        if not os.path.isfile(paths["segments"]):
            raise FileNotFoundError(f"No {lang} translation to burn: add --translate {lang}")
    if not os.path.isfile(paths["segments"]):
        karaoke = getattr(args, "karaoke", False) and os.path.isfile(paths["ass"])
        return burn_subtitles(video_path, paths["ass"] if karaoke else paths["srt"], execution_dir)
    style = subtitle_style(args)
    ass = subtitles_lib.to_ass(styled_cues(paths, execution_dir, args, style), style, video_size(video_path),
                               karaoke=bool(getattr(args, "karaoke", False)), labels=style["labels"])
    with open(paths["burn_ass"], "w", encoding="utf-8") as f:
        f.write(ass)
    return burn_subtitles(video_path, paths["burn_ass"], execution_dir)


def translated_paths(paths, lang):
    base = paths["txt"][:-len(".txt")] + "." + lang
    return {"txt": base + ".txt", "srt": base + ".srt", "vtt": base + ".vtt", "segments": base + "_segments.json"}


def speaker_mapping(execution_dir):
    path = os.path.join(execution_dir, "speakers.json")
    return speakers_lib.load_names_file(path) if os.path.isfile(path) else {}


def recording_stats(execution_dir, basename):
    """Speaker stats from the saved segments, with names applied ([] without diarization)."""
    path = os.path.join(execution_dir, basename + "_segments.json")
    if not os.path.isfile(path):
        return []
    try:
        return speaker_stats_lib.compute(subtitles_lib.load_segments(path), speaker_mapping(execution_dir))
    except (OSError, ValueError):
        return []


def write_speaker_stats(paths, execution_dir, basename):
    stats = recording_stats(execution_dir, basename)
    if not stats:
        return []
    speaker_stats_lib.write_csv(stats, paths["speaker_stats"])
    console.print("📊 [green]Talk time:[/green] " + " · ".join(f"{e['speaker']} {e['share_percent']:g}%" for e in stats)
                  + f" [dim]({os.path.basename(paths['speaker_stats'])})[/dim]")
    return stats


def needs_segments(paths, what):
    if os.path.isfile(paths["segments"]):
        return True
    console.print(f"⚠️ [yellow]{what} needs timings from a transcription made with this version "
                  f"({os.path.basename(paths['segments'])}); re-run with --force.[/yellow]")
    return False


def translate_outputs(paths, execution_dir, args):
    """--translate en,fr: <name>.<lang>.txt/.srt/.vtt with the original timings."""
    langs = translate_lib.parse_languages(getattr(args, "translate", None))
    if not langs or not needs_segments(paths, "Translation"):
        return
    if not OPENAI_API_KEY:
        console.print("⚠️ [bold yellow]OPENAI_API_KEY not set. Skipping translation.[/bold yellow]")
        return
    segments = subtitles_lib.load_segments(paths["segments"])
    mapping = speaker_mapping(execution_dir)
    model = getattr(args, "analysis_model", None) or analysis_lib.default_model()
    for lang in langs:
        out = translated_paths(paths, lang)
        if already_done(out["srt"], args):
            skipped(out["srt"])
            continue
        console.print(f"🌍 [bold cyan]Translating to {lang} ({model})...[/bold cyan]")
        translated = translate_lib.translate_segments(
            segments, lang, get_client(), model, log=lambda msg: console.print(f"   [dim]{msg}[/dim]"))
        for seg in translated:
            seg["speaker"] = mapping.get(seg["speaker"], seg["speaker"])
        subtitles_lib.save_segments(translated, out["segments"])
        with open(out["txt"], "w", encoding="utf-8") as f:
            f.write("".join(f"{s['speaker'] or 'SPEAKER_UNKNOWN'}: {s['text']}\n" for s in translated if s["text"]))
        write_subtitles(translated, out["txt"][:-len(".txt")],
                        dict(subtitle_options(args), karaoke=False))
        console.print(f"✅ [green]{lang}:[/green] {out['txt']}, {out['srt']}, {out['vtt']}")


def write_chapters(paths, execution_dir, args):
    if not needs_segments(paths, "Chapters"):
        return None
    if not OPENAI_API_KEY:
        console.print("⚠️ [bold yellow]OPENAI_API_KEY not set. Skipping chapters.[/bold yellow]")
        return None
    model = getattr(args, "analysis_model", None) or analysis_lib.default_model()
    console.print(f"📑 [bold cyan]Writing YouTube chapters ({model})...[/bold cyan]")
    chapters = reels_lib.make_chapters(
        subtitles_lib.load_segments(paths["segments"]), get_client(), model, getattr(args, "chunk_chars", None),
        speaker_mapping(execution_dir), log=lambda msg: console.print(f"   [dim]{msg}[/dim]"))
    text = reels_lib.chapters_text(chapters)
    with open(paths["chapters"], "w", encoding="utf-8") as f:
        f.write(text)
    console.print(text.rstrip())
    if len(chapters) < 3:
        console.print("   [dim]YouTube shows chapters only when there are at least 3.[/dim]")
    console.print(f"💾 [bold green]Chapters saved to:[/bold green] {paths['chapters']}")
    return chapters


def make_clips(video_path, paths, execution_dir, args):
    if not needs_segments(paths, "Clips"):
        return None
    if not video_path or not has_video(video_path):
        console.print("⚠️ [yellow]Clips need a video input. Skipping clips (for audio, try --audiogram best).[/yellow]")
        return None
    if not OPENAI_API_KEY:
        console.print("⚠️ [bold yellow]OPENAI_API_KEY not set. Skipping clips.[/bold yellow]")
        return None
    model = getattr(args, "analysis_model", None) or analysis_lib.default_model()
    count, low, high = args.clips, getattr(args, "clip_min", 20), getattr(args, "clip_max", 60)
    console.print(f"✂️ [bold cyan]Picking the {count} best moment(s) for clips ({model})...[/bold cyan]")
    segments = subtitles_lib.load_segments(paths["segments"])
    mapping = speaker_mapping(execution_dir)
    clips = reels_lib.pick_clips(segments, get_client(), model, count, low, high,
                                 getattr(args, "chunk_chars", None), mapping,
                                 log=lambda msg: console.print(f"   [dim]{msg}[/dim]"))
    if not clips:
        console.print("⚠️ [yellow]The model suggested no usable clips.[/yellow]")
        return []
    vertical = getattr(args, "clip_vertical", False)
    if vertical and not getattr(args, "subtitle_style", None) and not os.getenv("AUDIOBAKED_SUBTITLE_STYLE"):
        args = argparse.Namespace(**dict(vars(args), subtitle_style="vertical"))
    style = subtitle_style(args)
    cues = styled_cues(paths, execution_dir, args, style)
    os.makedirs(paths["clips_dir"], exist_ok=True)
    size = video_size(video_path)
    for i, clip in enumerate(clips, 1):
        name = f"clip_{i:02}_{reels_lib.slug(clip['title'])}.mp4"
        clip["file"] = os.path.join(os.path.basename(paths["clips_dir"]), name)
        console.print(f"   🎬 {reels_lib.fmt_ts(clip['start'])}–{reels_lib.fmt_ts(clip['end'])} {clip['title']}")
        reels_lib.cut_clip(video_path, clip, cues, style, os.path.join(paths["clips_dir"], name), size,
                           vertical=vertical, karaoke=bool(getattr(args, "karaoke", False)), labels=style["labels"])
    with open(paths["clips"], "w", encoding="utf-8") as f:
        json.dump({"clips": clips}, f, ensure_ascii=False, indent=2)
    console.print(f"💾 [bold green]{len(clips)} clip(s) saved to:[/bold green] {paths['clips_dir']}")
    return clips


def audiogram_needs_ai(paths, args):
    """True when --audiogram best has no earlier <name>_clips.json to reuse."""
    return str(getattr(args, "audiogram", None) or "").strip().lower() == "best" and not (
        paths and os.path.isfile(paths["clips"]))


def audiogram_audio(video_path, paths, execution_dir, basename):
    """The recording's audio: the input, else a copy a run left in the folder."""
    for path in (video_path, paths["listen"], paths["clean_audio"], os.path.join(execution_dir, basename + ".mp3")):
        if path and os.path.isfile(path):
            return path
    return None


def make_audiograms(video_path, paths, execution_dir, basename, args):
    if not needs_segments(paths, "Audiograms"):
        return None
    spec = audiogram_lib.parse_spec(args.audiogram)
    shape = getattr(args, "audiogram_shape", None) or "square"
    done = load_json_file(paths["audiograms"]) or {}
    if (not getattr(args, "force", False) and done.get("spec") == str(args.audiogram) and done.get("shape") == shape
            and all(os.path.isfile(os.path.join(execution_dir, a.get("file", ""))) for a in done.get("audiograms", []))):
        skipped(paths["audiograms"])
        return done["audiograms"]
    audio = audiogram_audio(video_path, paths, execution_dir, basename)
    if not audio:
        console.print("⚠️ [yellow]Audiograms need the recording's audio: run again on the file (or URL).[/yellow]")
        return None
    segments = subtitles_lib.load_segments(paths["segments"])
    mapping = speaker_mapping(execution_dir)

    def pick():
        if not OPENAI_API_KEY:
            console.print("⚠️ [bold yellow]OPENAI_API_KEY not set: --audiogram best needs it "
                          "(or give times, like --audiogram 1:20-2:05).[/bold yellow]")
            return []
        model = getattr(args, "analysis_model", None) or analysis_lib.default_model()
        count = getattr(args, "clips", 0) or 3
        console.print(f"✂️ [bold cyan]Picking the {count} best moment(s) for audiograms ({model})...[/bold cyan]")
        return reels_lib.pick_clips(segments, get_client(), model, count, getattr(args, "clip_min", 20),
                                    getattr(args, "clip_max", 60), getattr(args, "chunk_chars", None), mapping,
                                    log=lambda msg: console.print(f"   [dim]{msg}[/dim]"))

    saved = (load_json_file(paths["clips"]) or {}).get("clips") if spec == "best" else None
    total = reels_lib.duration(segments)
    moments = audiogram_lib.moments(spec, segments, total, pick, saved)
    if not moments:
        console.print("⚠️ [yellow]No moments for audiograms.[/yellow]")
        return []
    if spec == "all" and total > audiogram_lib.MAX_SECONDS:
        console.print(f"⚠️ [yellow]The whole recording is {reels_lib.fmt_ts(total)} long: the audiogram will take "
                      "a while (pick a part with --audiogram START-END).[/yellow]")

    if not getattr(args, "subtitle_style", None) and not os.getenv("AUDIOBAKED_SUBTITLE_STYLE"):
        args = argparse.Namespace(**dict(vars(args), subtitle_style="vertical"))  # big, bold, one idea per line
    style = audiogram_lib.style_for(subtitle_style(args), shape, getattr(args, "max_line_chars", None))
    cues = styled_cues(paths, execution_dir, argparse.Namespace(**dict(vars(args), max_line_chars=style["max_chars"])),
                       style)
    source = load_json_file(os.path.join(execution_dir, "source.json")) or {}
    default_title = str(source.get("title") or basename) if isinstance(source, dict) else basename
    os.makedirs(paths["audiograms_dir"], exist_ok=True)
    for old in done.get("audiograms", []) if isinstance(done.get("audiograms"), list) else []:
        old_path = os.path.join(execution_dir, str(old.get("file", "")))
        # Only files an earlier --audiogram run listed, inside its folder: nothing else is touched.
        if os.path.dirname(os.path.abspath(old_path)) == os.path.abspath(paths["audiograms_dir"]) and os.path.isfile(old_path):
            os.remove(old_path)
    made = []
    for i, m in enumerate(moments, 1):
        title = m["title"] or default_title
        name = f"audiogram_{i:02}_{reels_lib.slug(m['title'] or '') if m['title'] else shape}.mp4"
        out = os.path.join(paths["audiograms_dir"], name)
        console.print(f"   🎬 Audiogram {reels_lib.fmt_ts(m['start'])}–{reels_lib.fmt_ts(m['end'])} {title}")
        audiogram_lib.render(audio, m["start"], m["end"], cues, style, out, shape, title,
                             getattr(args, "audiogram_image", None),
                             getattr(args, "audiogram_color", None) or audiogram_lib.DEFAULT_BACKGROUND,
                             karaoke=bool(getattr(args, "karaoke", False)), labels=style["labels"])
        made.append({"start": m["start"], "end": m["end"], "title": title,
                     "file": os.path.join(os.path.basename(paths["audiograms_dir"]), name)})
    with open(paths["audiograms"], "w", encoding="utf-8") as f:
        json.dump({"spec": str(args.audiogram), "shape": shape, "audiograms": made}, f, ensure_ascii=False, indent=2)
    console.print(f"💾 [bold green]{len(made)} audiogram(s) saved to:[/bold green] {paths['audiograms_dir']}")
    return made


def load_json_file(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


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

    stats = recording_stats(output_dir, basename)
    analysis, notes = analysis_lib.analyze(
        text,
        client=get_client(),
        model=model,
        system_prompt=system_prompt,
        chunk_chars=getattr(options, "chunk_chars", None),
        log=lambda msg: console.print(f"   [dim]{msg}[/dim]"),
        context="Talk time per speaker:\n" + speaker_stats_lib.summary(stats) if stats else None,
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
    if client:
        console.print("🏷️ [cyan]Guessing speaker names...[/cyan]")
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
        "clean_audio": path("_clean.wav"),
        "listen": path("_listen.m4a"),
        "chapters": path("_chapters.txt"),
        "clips": path("_clips.json"),
        "clips_dir": path("_clips"),
        "audiograms": path("_audiograms.json"),
        "audiograms_dir": path("_audiograms"),
        "video": path("_subtitled.mp4"),
        "analysis": path("_analysis.md"),
        "actions": path("_actions.json"),
        "speaker_stats": path("_speakers.csv"),
        "minutes": path("_minutes.docx"),
    }


def already_done(path, args):
    """True when an output exists and --force wasn't given."""
    return os.path.isfile(path) and not getattr(args, "force", False)


def wants_burn(args):
    return bool(args.burn) and not args.export_only and not args.extract_audio


def wants_clips(args):
    return bool(getattr(args, "clips", 0)) and not args.export_only


AI_FLAGS = {"analyze": False, "action_items": False, "chapters": False, "clips": 0, "translate": None,
            "guess_speaker_names": False}


def pending_ai_steps(paths, args, video_path=None):
    """The AI steps this run will actually make requests for (finished ones are skipped)."""
    steps, langs = [], 0
    if getattr(args, "guess_speaker_names", False):
        steps.append("guess_names")
    if paths:
        wanted = translate_lib.parse_languages(getattr(args, "translate", None))
        langs = sum(1 for lang in wanted if not already_done(translated_paths(paths, lang)["srt"], args))
        if langs:
            steps.append("translate")
    checks = [("analysis", args.analyze, "analysis"), ("action_items", getattr(args, "action_items", False), "actions"),
              ("chapters", getattr(args, "chapters", False), "chapters"), ("clips", wants_clips(args), "clips"),
              ("clips", audiogram_needs_ai(paths, args), "audiograms")]
    for step, wanted, key in checks:
        if wanted and not (paths and already_done(paths[key], args)) and step not in steps:
            steps.append(step)
    return steps, langs


def ai_budget(text, steps, langs, args):
    """Print the cost estimate. Returns False when the AI steps must not run
    (--estimate, or over --max-cost)."""
    if not steps or not OPENAI_API_KEY:
        return True
    model = getattr(args, "analysis_model", None) or analysis_lib.default_model()
    est = costs_lib.estimate(text, model, steps, getattr(args, "chunk_chars", None), langs)
    console.print("💰 [bold]Estimated AI cost[/bold]")
    for line in costs_lib.describe(est):
        console.print(f"   [dim]{line}[/dim]")
    if getattr(args, "estimate", False):
        console.print("🧮 [yellow]--estimate: no AI requests made.[/yellow]")
        return False
    limit = getattr(args, "max_cost", None)
    if limit is not None:
        if est["usd"] is None:
            console.print("⚠️ [yellow]Can't check --max-cost: unknown price for this model "
                          "(set AUDIOBAKED_PRICE_IN / AUDIOBAKED_PRICE_OUT).[/yellow]")
        elif est["usd"] > limit:
            console.print(f"⛔ [bold yellow]Estimated {costs_lib.fmt_usd(est['usd'])} is over --max-cost "
                          f"{costs_lib.fmt_usd(limit)}: skipping the AI steps.[/bold yellow]")
            return False
    return True


def report_usage(args):
    usage = costs_lib.USAGE
    if usage["requests"]:
        model = getattr(args, "analysis_model", None) or analysis_lib.default_model()
        usd = costs_lib.cost(model, usage["input"], usage["output"], reasoning=False)
        console.print(f"🧾 [dim]AI usage: {usage['requests']} request(s), {usage['input']:,} in / "
                      f"{usage['output']:,} out tokens ≈ {costs_lib.fmt_usd(usd)}[/dim]")
    costs_lib.reset()


def finish(execution_dir, basename, transcript, args, video_path=None):
    """Everything after transcription: speaker names, burn-in, analysis, action items."""
    paths = output_paths(execution_dir, basename)
    costs_lib.reset()
    steps, langs = pending_ai_steps(paths, args, video_path)
    if not ai_budget(transcript, steps, langs, args):
        args = argparse.Namespace(**dict(vars(args), **AI_FLAGS))
        if audiogram_needs_ai(paths, args):
            args.audiogram = None  # "best" asks the AI; explicit times still run
    try:
        return _finish(paths, execution_dir, basename, transcript, args, video_path)
    finally:
        report_usage(args)


def _finish(paths, execution_dir, basename, transcript, args, video_path):
    named = [p for p in (paths["txt"], paths["srt"], paths["vtt"]) if os.path.isfile(p)]
    transcript = name_speakers(transcript, named, execution_dir, args)
    write_speaker_stats(paths, execution_dir, basename)  # cheap, and names may have changed
    translate_outputs(paths, execution_dir, args)

    if args.export_only:
        console.print("🗃️ [yellow]Export-only mode enabled. Skipping video rendering.[/yellow]")
    elif wants_burn(args):
        if already_done(paths["video"], args):
            skipped(paths["video"])
        elif video_path:
            burn_styled(video_path, paths, execution_dir, args)

    if getattr(args, "chapters", False):
        if already_done(paths["chapters"], args):
            skipped(paths["chapters"])
        else:
            write_chapters(paths, execution_dir, args)
    if getattr(args, "clips", 0):
        if args.export_only:
            console.print("🗃️ [yellow]Export-only mode: skipping clips.[/yellow]")
        elif already_done(paths["clips"], args):
            skipped(paths["clips"])
        else:
            make_clips(video_path, paths, execution_dir, args)
    if getattr(args, "audiogram", None):
        make_audiograms(video_path, paths, execution_dir, basename, args)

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
    if getattr(args, "minutes", False):
        write_minutes(paths, execution_dir, basename, args)  # cheap: always rebuilt from the latest files
    return execution_dir


def write_minutes(paths, execution_dir, basename, args):
    path, info = minutes_lib.build(execution_dir, basename, paths["minutes"], getattr(args, "language", None))
    console.print(f"📝 [green]Minutes saved to:[/green] {path}")
    missing = [flag for flag, have in (("--analyze", info["analysis"]), ("--action-items", info["actions"] is not None))
               if not have]
    if missing:
        console.print(f"💡 [dim]Add {' and '.join(missing)} for fuller minutes.[/dim]")
    return path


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
        level = getattr(args, "clean_audio", None)
        with (audio_lib.cleaned(audio_path, level, keep_as=paths["clean_audio"] if getattr(args, "keep_clean_audio", False)
                                else None) if level else contextlib.nullcontext(audio_path)) as source:
            if level:
                console.print(f"🧽 [cyan]Cleaned up the audio ({level}) before transcribing.[/cyan]")
            _, _, transcript, _ = transcribe(source, args.model, execution_dir, args.language,
                                             speaker_hints(args), vocabulary_options(args), subtitle_options(args))

    if getattr(args, "listen_copy", False) and not os.path.isfile(paths["listen"]):
        try:
            audio_lib.listen_copy(input_path, paths["listen"])
        except (OSError, subprocess.CalledProcessError) as e:
            console.print(f"⚠️ [yellow]No listening copy for the editor:[/yellow] {e}")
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
        burn_pending = (wants_burn(args) and not os.path.isfile(paths["video"])) or (
            wants_clips(args) and not os.path.isfile(paths["clips"])) or (
            getattr(args, "audiogram", None) and not audiogram_audio(None, paths, previous, basename))
        if os.path.isfile(paths["txt"]) and os.path.isfile(paths["srt"]) and not burn_pending:
            console.print(f"⏭️  [dim]Already transcribed:[/dim] {url} → {previous} [dim](no download needed)[/dim]")
            fill_missing_subtitles(paths, previous, args)
            return finish(previous, basename, read_transcript(paths["txt"]), args)

    # Burning subtitles and cutting clips need the video; everything else only needs the audio.
    audio_only = not ((args.burn and not args.export_only) or wants_clips(args))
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


def process_input(item, args):
    if is_url(item):
        return process_url(item, args)
    if os.path.isfile(item):
        return process_file(item, args)
    raise FileNotFoundError(f"File not found: {item}")


def notified(run, source, args):
    """run() (which returns the execution dir), then tell args.notify's webhook how it went."""
    if not args.notify:
        return run()
    started = time.time()
    try:
        execution_dir = run()
    except Exception as e:
        name = source if is_url(source) else os.path.splitext(os.path.basename(source))[0]
        _notify(args.notify, notify_lib.payload(name, "failed", source=source, error=str(e) or e.__class__.__name__,
                                                seconds=time.time() - started))
        raise
    name = os.path.basename(execution_dir)
    files = sorted(f for f in os.listdir(execution_dir)
                   if not f.startswith(".") and os.path.isfile(os.path.join(execution_dir, f)))
    _notify(args.notify, notify_lib.payload(name, "done", source=source, files=files, seconds=time.time() - started,
                                            summary=notify_lib.analysis_summary(execution_dir, name)))
    return execution_dir


def _notify(url, body):
    problem = notify_lib.send(url, body)
    console.print(f"⚠️ [yellow]Webhook failed:[/yellow] {problem}" if problem else "🔔 Webhook sent.")


def main():
    parser = argparse.ArgumentParser(description="🍃 AudioBaked: Transcribe, burn, and analyze audio & video files or URLs.")

    parser.add_argument("--version", action="version", version=f"audiobaked {__version__}")
    parser.add_argument("file", nargs='*', default=None,
                        help="Path(s) to video/audio files, or URLs (Instagram, YouTube, TikTok...)")
    parser.add_argument("--extract-audio", action="store_true", help="Extract audio from video before processing")
    parser.add_argument("--burn", action="store_true", help="Burn subtitles into the video")
    parser.add_argument("--clean-audio", nargs="?", const="light", choices=list(audio_lib.FILTERS), metavar="LEVEL",
                        help="Reduce noise and even out loudness before transcribing: light (default) or strong")
    parser.add_argument("--keep-clean-audio", action="store_true",
                        help="Also save the cleaned audio as <name>_clean.wav, to listen to it")
    parser.add_argument("--listen-copy", action="store_true",
                        help="Save a small <name>_listen.m4a, so the web UI's transcript editor can play the audio")
    parser.add_argument("--export-only", action="store_true", help="Only export the transcript (.srt and .txt)")
    parser.add_argument("--analyze", action="store_true", help="Send transcript to OpenAI for analysis")
    parser.add_argument("--action-items", action="store_true",
                        help="Extract action items (task, owner, due date) to <name>_actions.json and .csv")
    parser.add_argument("--minutes", action="store_true",
                        help="Write <name>_minutes.docx: the analysis, action items and talk time in a Word document "
                             "(best with --analyze --action-items)")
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
    style.add_argument("--burn-language", metavar="LANG",
                       help="Burn a translation made with --translate instead of the original subtitles")
    reels = parser.add_argument_group("Translation, chapters and clips (need OPENAI_API_KEY)")
    reels.add_argument("--translate", metavar="LANGS",
                       help="Translate subtitles and transcript, e.g. 'en' or 'en,pt-BR' -> <name>.<lang>.srt/.vtt/.txt")
    reels.add_argument("--chapters", action="store_true", help="Write YouTube chapters to <name>_chapters.txt")
    reels.add_argument("--clips", type=int, default=0, metavar="N",
                       help="Cut the N best moments into <name>_clips/ with burned-in subtitles")
    reels.add_argument("--clip-min", type=int, default=20, metavar="SEC", help="Shortest clip (default 20)")
    reels.add_argument("--clip-max", type=int, default=60, metavar="SEC", help="Longest clip (default 60)")
    reels.add_argument("--clip-vertical", action="store_true",
                       help="Crop clips to 9:16 (1080x1920) for Reels/Shorts/TikTok; uses the vertical style")
    reels.add_argument("--audiogram", metavar="WHAT",
                       help="Captioned waveform videos into <name>_audiograms/: 'best' (the AI picks --clips N "
                            "moments, default 3), 'all', or times like '1:20-2:05,5:00-5:30'")
    reels.add_argument("--audiogram-shape", choices=list(audiogram_lib.SHAPES), default="square",
                       help="square 1080x1080 (default), vertical 1080x1920, or wide 1920x1080")
    reels.add_argument("--audiogram-image", metavar="FILE", help="Background picture (e.g. the podcast cover)")
    reels.add_argument("--audiogram-color", metavar="#RRGGBB",
                       help=f"Background colour without an image (default {audiogram_lib.DEFAULT_BACKGROUND})")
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
    watch = parser.add_argument_group("Watch folder")
    watch.add_argument("--watch", metavar="DIR",
                       help="Keep running and process each new recording that appears in DIR, with the other options")
    watch.add_argument("--watch-interval", type=float, default=10.0, metavar="SECONDS",
                       help="How often to look for new files (default: 10)")
    watch.add_argument("--watch-recursive", action="store_true", help="Also watch DIR's subfolders")
    watch.add_argument("--watch-existing", action="store_true",
                       help="On the first run on DIR, also process the files already there")
    parser.add_argument("--notify", default=None, metavar="URL",
                        help="POST each finished recording to this webhook, Slack-compatible "
                             "(default: AUDIOBAKED_WEBHOOK_URL)")
    parser.add_argument("--preset", default=None,
                        help="Analysis prompt preset: " + ", ".join(analysis_lib.list_presets())
                             + " (default: OPENAI_SYSTEM_PROMPT, else AUDIOBAKED_PRESET, else general)")
    parser.add_argument("--prompt-file", default=None, help="Use the analysis instructions in this file")
    parser.add_argument("--list-presets", action="store_true", help="Show the analysis presets and exit")
    parser.add_argument("--analysis-model", default=None,
                        help=f"Model for --analyze (default: {analysis_lib.DEFAULT_MODEL}; "
                             "env: AUDIOBAKED_ANALYSIS_MODEL)")
    parser.add_argument("--estimate", action="store_true",
                        help="Show what the AI steps would cost, without making any AI request")
    parser.add_argument("--max-cost", type=float, metavar="USD",
                        help="Skip the AI steps for an input when their estimated cost is over this")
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

    try:
        args.notify = notify_lib.webhook_url(args.notify)
    except ValueError as e:
        parser.error(f"--notify: {e}")

    for name in ("num_speakers", "min_speakers", "max_speakers"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.min_speakers and args.max_speakers and args.min_speakers > args.max_speakers:
        parser.error("--min-speakers cannot be greater than --max-speakers")
    if args.max_line_chars is not None and not 10 <= args.max_line_chars <= 200:
        parser.error("--max-line-chars must be between 10 and 200")
    if args.max_lines is not None and not 1 <= args.max_lines <= 5:
        parser.error("--max-lines must be between 1 and 5")
    try:
        langs = translate_lib.parse_languages(args.translate)
    except ValueError as e:
        parser.error(str(e))
    if args.burn_language and args.burn_language not in langs:
        parser.error("--burn-language must be one of the --translate languages")
    if not 0 <= args.clips <= 20:
        parser.error("--clips must be between 0 and 20")
    if args.audiogram:
        try:
            audiogram_lib.parse_spec(args.audiogram)
            audiogram_lib.hex_color(args.audiogram_color or audiogram_lib.DEFAULT_BACKGROUND)
        except ValueError as e:
            parser.error(str(e))
        if args.audiogram_image and not os.path.isfile(args.audiogram_image):
            parser.error(f"--audiogram-image: file not found: {args.audiogram_image}")
    if not 5 <= args.clip_min <= args.clip_max <= 600:
        parser.error("--clip-min/--clip-max: need 5 <= min <= max <= 600 seconds")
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
        steps = ["analysis"] + (["action_items"] if args.action_items else [])
        if ai_budget(transcript_text, steps, 0, args):
            analyze_transcript(transcript_text, basename, output_dir, args)
            if args.action_items:
                extract_action_items(transcript_text, basename, output_dir, args)
            report_usage(args)
        if args.minutes:
            write_minutes(output_paths(output_dir or ".", basename), output_dir or ".", basename, args)
        return

    if args.watch:
        if args.file or args.urls:
            parser.error("--watch takes no files or URLs: it processes what appears in the folder")
        if not os.path.isdir(args.watch):
            parser.error(f"--watch: not a folder: {args.watch}")
        if args.watch_interval < 1:
            parser.error("--watch-interval must be at least 1 second")

        def process(path):
            console.rule(os.path.basename(path))
            name = watch_lib.output_name(path, args.watch) if args.watch_recursive else None
            with watch_lib.named(path, name) as source:
                notified(lambda: process_file(source, args), path, args)

        watch_lib.Watcher(args.watch, args.output_dir, process, recursive=args.watch_recursive,
                          existing=args.watch_existing,
                          log=lambda msg: console.print(f"👀 {msg}")).run(args.watch_interval)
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
            notified(lambda: process_input(item, args), item, args)
        except Exception as e:  # keep going with the rest of the batch
            failures.append((item, str(e)))
            console.print(f"❌ [red]Failed:[/red] {item}\n   {e}")

    if failures:
        console.print(f"\n⚠️ [bold yellow]{len(failures)} of {len(inputs)} item(s) failed.[/bold yellow]")
        if any(is_url(item) for item, _ in failures) and not (args.cookies_from_browser or args.cookies):
            console.print("💡 Login-gated sites (e.g. Instagram) usually need [bold]--cookies-from-browser chrome[/bold].")
        raise SystemExit(1)  # so scripts, CI and --urls batches can tell something failed


if __name__ == "__main__":
    main()