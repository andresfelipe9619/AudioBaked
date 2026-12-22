"""Download audio/video from a URL with yt-dlp, process it, then delete it.

Works with anything yt-dlp supports: Instagram reels/posts, YouTube, TikTok,
X/Twitter, Facebook, Vimeo, etc. Downloads go to a temporary folder that is
removed as soon as processing finishes (or fails), unless keep_dir is given.

Logged-in content (e.g. Instagram) needs your browser session cookies:

    cookies_from_browser="chrome"              # default Chrome profile
    cookies_from_browser="chrome:Profile 1"    # a specific profile
    cookies_file="cookies.txt"                 # Netscape cookies.txt export

Cookies are read locally by yt-dlp and only sent to the site being downloaded.
Never commit a cookies.txt file (it is gitignored).
"""
import os
import re
import shutil
import tempfile
from contextlib import contextmanager

from rich.console import Console

console = Console()

URL_RE = re.compile(r"^https?://", re.IGNORECASE)


def is_url(value):
    return bool(value) and bool(URL_RE.match(value.strip()))


def read_url_list(path):
    """Read one URL per line; blank lines and lines starting with # are ignored."""
    urls = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    return urls


def parse_browser_spec(spec):
    """'chrome' -> ('chrome',) ; 'chrome:Profile 1' -> ('chrome', 'Profile 1')."""
    if not spec:
        return None
    browser, _, profile = spec.partition(":")
    browser = browser.strip().lower()
    profile = profile.strip()
    return (browser, profile) if profile else (browser,)


def build_ydl_opts(dest_dir, audio_only=True, cookies_from_browser=None, cookies_file=None):
    opts = {
        "outtmpl": os.path.join(dest_dir, "%(uploader,channel,extractor)s_%(id)s.%(ext)s"),
        "restrictfilenames": True,   # safe ASCII filenames -> clean output folder names
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "format": "bestaudio/best" if audio_only else "bestvideo*+bestaudio/best",
    }
    if not audio_only:
        opts["merge_output_format"] = "mp4"
    browser = parse_browser_spec(cookies_from_browser)
    if browser:
        opts["cookiesfrombrowser"] = browser
    if cookies_file:
        opts["cookiefile"] = cookies_file
    return opts


def _downloaded_path(ydl, info, dest_dir):
    """Find the final file yt-dlp wrote (after any merge)."""
    for item in info.get("requested_downloads") or []:
        path = item.get("filepath")
        if path and os.path.isfile(path):
            return path
    path = ydl.prepare_filename(info)
    if os.path.isfile(path):
        return path
    stem = os.path.splitext(os.path.basename(path))[0]
    for name in os.listdir(dest_dir):
        if name.startswith(stem):
            return os.path.join(dest_dir, name)
    raise RuntimeError("yt-dlp finished but no downloaded file was found")


def download_media(url, dest_dir, audio_only=True, cookies_from_browser=None, cookies_file=None):
    """Download one URL into dest_dir. Returns (file_path, metadata dict)."""
    try:
        import yt_dlp
    except ImportError as e:
        raise RuntimeError("yt-dlp is not installed: pip install yt-dlp") from e

    opts = build_ydl_opts(dest_dir, audio_only, cookies_from_browser, cookies_file)
    kind = "audio" if audio_only else "video"
    console.print(f"⬇️  [bold cyan]Downloading {kind}:[/bold cyan] {url}")
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info.get("_type") == "playlist":  # e.g. carousel posts: take the first video
            entries = [e for e in info.get("entries") or [] if e]
            if not entries:
                raise RuntimeError("No downloadable media found at this URL")
            info = entries[0]
        path = _downloaded_path(ydl, info, dest_dir)

    meta = {
        "url": url,
        "id": info.get("id"),
        "title": info.get("title"),
        "uploader": info.get("uploader") or info.get("channel"),
        "upload_date": info.get("upload_date"),
        "duration": info.get("duration"),
        "extractor": info.get("extractor_key") or info.get("extractor"),
        "description": info.get("description"),
    }
    console.print(f"✅ [green]Downloaded:[/green] {os.path.basename(path)}")
    return path, meta


@contextmanager
def downloaded(url, audio_only=True, cookies_from_browser=None, cookies_file=None, keep_dir=None):
    """Context manager: download, yield (path, meta), then delete the media.

    If keep_dir is set, the media is saved there and NOT deleted.
    """
    if keep_dir:
        os.makedirs(keep_dir, exist_ok=True)
        yield download_media(url, keep_dir, audio_only, cookies_from_browser, cookies_file)
        return

    tmp_dir = tempfile.mkdtemp(prefix="audiobaked_")
    try:
        yield download_media(url, tmp_dir, audio_only, cookies_from_browser, cookies_file)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        console.print("🧹 [dim]Downloaded media deleted.[/dim]")


def add_download_args(parser):
    """Shared CLI flags for URL input."""
    group = parser.add_argument_group("URL input (yt-dlp)")
    group.add_argument("--urls", help="Text file with one URL per line (# for comments)")
    group.add_argument(
        "--cookies-from-browser",
        metavar="BROWSER[:PROFILE]",
        default=os.getenv("AUDIOBAKED_COOKIES_FROM_BROWSER"),
        help="Use your browser session for logged-in sites, e.g. chrome or 'chrome:Profile 1' "
             "(env: AUDIOBAKED_COOKIES_FROM_BROWSER)",
    )
    group.add_argument("--cookies", help="Path to a Netscape cookies.txt file (alternative to --cookies-from-browser)")
    group.add_argument("--keep-media", metavar="DIR", help="Keep downloaded media in DIR instead of deleting it")
    return group


def collect_inputs(positional, urls_file):
    """Merge positional files/URLs with the --urls list, preserving order."""
    inputs = list(positional or [])
    if urls_file:
        inputs.extend(read_url_list(urls_file))
    return inputs
