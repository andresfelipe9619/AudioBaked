"""Pure helpers in downloader.py (no network, no yt-dlp needed)."""
import os

import pytest

from audiobaked import downloader
@pytest.mark.parametrize("value, expected", [
    ("https://www.instagram.com/reel/abc/", True),
    ("HTTP://example.com", True),
    ("  https://youtu.be/x", True),
    ("video.mp4", False),
    ("ftp://example.com/a", False),
    ("", False),
    (None, False),
])
def test_is_url(value, expected):
    assert downloader.is_url(value) is expected


def test_read_url_list_skips_blanks_and_comments(tmp_path):
    f = tmp_path / "urls.txt"
    f.write_text("# reels\nhttps://a.com/1\n\n  https://a.com/2  \n#https://skip.me\n", encoding="utf-8")
    assert downloader.read_url_list(str(f)) == ["https://a.com/1", "https://a.com/2"]


def test_collect_inputs_keeps_order(tmp_path):
    f = tmp_path / "urls.txt"
    f.write_text("https://a.com/1\n", encoding="utf-8")
    assert downloader.collect_inputs(["x.mp4"], str(f)) == ["x.mp4", "https://a.com/1"]
    assert downloader.collect_inputs(None, None) == []


@pytest.mark.parametrize("spec, expected", [
    ("chrome", ("chrome",)),
    ("Chrome:Profile 1", ("chrome", "Profile 1")),
    ("firefox: ", ("firefox",)),
    (None, None),
    ("", None),
])
def test_parse_browser_spec(spec, expected):
    assert downloader.parse_browser_spec(spec) == expected


def test_ydl_opts_audio_vs_video_and_cookies(tmp_path):
    audio = downloader.build_ydl_opts(str(tmp_path))
    assert audio["format"] == "bestaudio/best" and "merge_output_format" not in audio
    assert audio["outtmpl"].startswith(str(tmp_path) + os.sep)
    assert "cookiesfrombrowser" not in audio and "cookiefile" not in audio

    video = downloader.build_ydl_opts(str(tmp_path), audio_only=False,
                                      cookies_from_browser="chrome:Work", cookies_file="c.txt")
    assert video["merge_output_format"] == "mp4"
    assert video["cookiesfrombrowser"] == ("chrome", "Work")
    assert video["cookiefile"] == "c.txt"


def test_downloaded_deletes_temp_folder(monkeypatch):
    seen = {}

    def fake_download(url, dest_dir, *args):
        path = os.path.join(dest_dir, "clip.m4a")
        open(path, "w").close()
        seen["dir"] = dest_dir
        return path, {"url": url}

    monkeypatch.setattr(downloader, "download_media", fake_download)
    with downloader.downloaded("https://a.com/1") as (path, meta):
        assert os.path.isfile(path) and meta == {"url": "https://a.com/1"}
    assert not os.path.exists(seen["dir"])

    with pytest.raises(RuntimeError):  # deleted even when processing fails
        with downloader.downloaded("https://a.com/2"):
            raise RuntimeError("boom")
    assert not os.path.exists(seen["dir"])


def test_keep_media_dir_is_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader, "download_media",
                        lambda url, dest_dir, *a: (os.path.join(dest_dir, "x.m4a"), {}))
    keep = tmp_path / "media"
    with downloader.downloaded("https://a.com/1", keep_dir=str(keep)):
        pass
    assert keep.is_dir()
