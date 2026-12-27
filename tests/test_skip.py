"""Skipping finished work in main.py, and --force."""
import argparse
import json

import pytest

from audiobaked import main
def make_args(tmp_path, **kw):
    base = dict(output_dir=str(tmp_path / "out"), model="tiny", language=None, extract_audio=False,
                burn=False, export_only=True, analyze=False, action_items=False, force=False,
                num_speakers=None, min_speakers=None, max_speakers=None,
                speaker_names=None, speaker_names_file=None, guess_speaker_names=False,
                cookies_from_browser=None, cookies=None, keep_media=None)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def calls(monkeypatch):
    calls = []

    def transcribe(path, model, out_dir, language=None, hints=None, asr_options=None, sub_options=None):
        calls.append(("transcribe", path))
        base = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        with open(f"{out_dir}/{base}.txt", "w", encoding="utf-8") as f:
            f.write("SPEAKER_00: hola\n")
        with open(f"{out_dir}/{base}.srt", "w", encoding="utf-8") as f:
            f.write("1\n00:00:00,000 --> 00:00:01,000\nSPEAKER_00: hola\n\n")
        return f"{out_dir}/{base}.srt", f"{out_dir}/{base}.txt", "SPEAKER_00: hola", base

    def analyze(text, base, out_dir, options=None):
        calls.append(("analyze", text))
        open(f"{out_dir}/{base}_analysis.md", "w").write("R")

    def actions(text, base, out_dir, options=None):
        calls.append(("actions", text))
        open(f"{out_dir}/{base}_actions.json", "w").write("{}")

    def burn(video, srt, out_dir=None):
        calls.append(("burn", video))
        base = video.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        open(f"{out_dir}/{base}_subtitled.mp4", "w").write("v")

    monkeypatch.setattr(main, "transcribe", transcribe)
    monkeypatch.setattr(main, "analyze_transcript", analyze)
    monkeypatch.setattr(main, "extract_action_items", actions)
    monkeypatch.setattr(main, "burn_subtitles", burn)
    return calls


def test_second_run_reuses_everything(tmp_path, calls):
    media = tmp_path / "call.mp4"
    media.write_bytes(b"x")
    args = make_args(tmp_path, analyze=True, action_items=True, burn=True, export_only=False)
    main.process_file(str(media), args)
    assert [c[0] for c in calls] == ["transcribe", "burn", "analyze", "actions"]

    calls.clear()
    main.process_file(str(media), args)
    assert calls == []


def test_new_step_runs_on_the_saved_transcript(tmp_path, calls):
    media = tmp_path / "call.mp3"
    media.write_bytes(b"x")
    main.process_file(str(media), make_args(tmp_path))
    calls.clear()
    main.process_file(str(media), make_args(tmp_path, analyze=True))
    assert calls == [("analyze", "SPEAKER_00: hola")]


def test_force_redoes_everything(tmp_path, calls):
    media = tmp_path / "call.mp3"
    media.write_bytes(b"x")
    args = make_args(tmp_path, analyze=True)
    main.process_file(str(media), args)
    calls.clear()
    main.process_file(str(media), make_args(tmp_path, analyze=True, force=True))
    assert [c[0] for c in calls] == ["transcribe", "analyze"]


def test_names_apply_to_a_saved_transcript(tmp_path, calls):
    media = tmp_path / "call.mp3"
    media.write_bytes(b"x")
    main.process_file(str(media), make_args(tmp_path))
    main.process_file(str(media), make_args(tmp_path, speaker_names="Ana"))
    assert (tmp_path / "out" / "call" / "call.txt").read_text(encoding="utf-8") == "Ana: hola\n"


def test_url_already_done_needs_no_download(tmp_path, calls, monkeypatch):
    out = tmp_path / "out" / "ana_123"
    out.mkdir(parents=True)
    (out / "ana_123.txt").write_text("SPEAKER_00: hola\n", encoding="utf-8")
    (out / "ana_123.srt").write_text("1\n", encoding="utf-8")
    (out / "source.json").write_text(json.dumps({"url": "https://a.com/reel/1"}))
    monkeypatch.setattr(main, "downloaded", lambda *a, **k: pytest.fail("should not download"))

    assert main.process_url("https://a.com/reel/1", make_args(tmp_path, analyze=True)) == str(out)
    assert calls == [("analyze", "SPEAKER_00: hola")]


def test_url_downloads_again_when_burn_is_missing_or_forced(tmp_path, calls, monkeypatch):
    out = tmp_path / "out" / "ana_123"
    out.mkdir(parents=True)
    (out / "ana_123.txt").write_text("SPEAKER_00: hola\n", encoding="utf-8")
    (out / "ana_123.srt").write_text("1\n", encoding="utf-8")
    (out / "source.json").write_text(json.dumps({"url": "https://a.com/reel/1"}))
    downloads = []

    from contextlib import contextmanager

    @contextmanager
    def fake_downloaded(url, **kw):
        downloads.append(kw["audio_only"])
        media = tmp_path / "ana_123.mp4"
        media.write_bytes(b"x")
        yield str(media), {"url": url}

    monkeypatch.setattr(main, "downloaded", fake_downloaded)
    main.process_url("https://a.com/reel/1", make_args(tmp_path, burn=True, export_only=False))
    assert downloads == [False]                       # needs the video
    assert [c[0] for c in calls] == ["burn"]          # but not a new transcription

    calls.clear()
    main.process_url("https://a.com/reel/1", make_args(tmp_path, force=True))
    assert downloads == [False, True] and [c[0] for c in calls] == ["transcribe"]


def test_find_previous_run_ignores_broken_metadata(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "source.json").write_text("{broken")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "source.json").write_text(json.dumps(["not", "a", "dict"]))
    assert main.find_previous_run("https://x", str(tmp_path)) is None
    assert main.find_previous_run("https://x", str(tmp_path / "missing")) is None


def test_exit_code_when_an_item_fails(tmp_path, monkeypatch):
    import pytest
    from audiobaked import main
    monkeypatch.setattr("sys.argv", ["audiobaked", str(tmp_path / "missing.mp4"), "--export-only",
                                     "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        main.main()
    assert e.value.code == 1
