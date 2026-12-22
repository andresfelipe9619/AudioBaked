"""Watch-folder mode (main.py --watch DIR): process new recordings as they appear.

Every --watch-interval seconds the folder is scanned for audio and video
files. A file is processed once its size and modification time stop changing
between two scans, so a recording that is still being written (Zoom, OBS, a
copy in progress) is left alone until it is finished.

What has been processed is remembered in <output-dir>/.audiobaked-watch.json,
so a restart doesn't redo anything. On the first run on a folder, the files
already in it are only noted, not processed, unless --watch-existing is given.
"""
import contextlib
import json
import os
import re
import shutil
import tempfile
import time

MEDIA_SUFFIXES = (
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma",
)
STATE_FILE = ".audiobaked-watch.json"


def scan(folder, recursive=False, skip_dir=None):
    """Media files in folder (skipping hidden files, and skip_dir, e.g. the output folder)."""
    skip_dir = os.path.abspath(skip_dir) if skip_dir else None
    found = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".")
                         and os.path.abspath(os.path.join(root, d)) != skip_dir)
        for name in sorted(files):
            if not name.startswith(".") and name.lower().endswith(MEDIA_SUFFIXES):
                found.append(os.path.abspath(os.path.join(root, name)))
        if not recursive:
            break
    return found


def output_name(path, root):
    """For a file in a subfolder of root, a name that includes the folders
    ("2024-05-02 Standup/zoom_0.mp4" -> "2024-05-02 Standup_zoom_0"), so recordings that share
    a file name don't share an output folder. None for files directly in root."""
    parts = os.path.relpath(path, root).split(os.sep)
    if len(parts) < 2:
        return None
    name = "_".join(parts[:-1] + [os.path.splitext(parts[-1])[0]])
    return re.sub(r'[<>:"/\\|?*]', "_", name)[:150]


@contextlib.contextmanager
def named(path, name):
    """Yield a path to the same file under `name` (a temporary link), so outputs take that name."""
    if not name:
        yield path
        return
    tmp = tempfile.mkdtemp(prefix="audiobaked-watch-")
    link = os.path.join(tmp, name + os.path.splitext(path)[1])
    try:
        try:
            os.symlink(os.path.abspath(path), link)
        except (OSError, NotImplementedError):  # e.g. Windows without symlink rights
            yield path
        else:
            yield link
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def signature(path):
    st = os.stat(path)
    return [st.st_size, int(st.st_mtime)]


class Watcher:
    def __init__(self, folder, output_dir, process, recursive=False, existing=False, log=print):
        self.folder = os.path.abspath(folder)
        self.output_dir = output_dir
        self.process = process
        self.recursive = recursive
        self.log = log
        self.state_path = os.path.join(output_dir, STATE_FILE)
        self.state = self._load()
        self.pending = {}  # path -> signature at the last scan, until it stops changing
        folders = self.state.setdefault("folders", [])
        if self.folder not in folders:
            folders.append(self.folder)
            if not existing:
                for path in self._scan():
                    self.state["done"][path] = signature(path)
            self._save()

    def _load(self):
        try:
            with open(self.state_path, encoding="utf-8") as f:
                state = json.load(f)
        except (OSError, ValueError):
            state = {}
        state.setdefault("done", {})
        return state

    def _save(self):
        os.makedirs(self.output_dir, exist_ok=True)
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.state_path)

    def _scan(self):
        return scan(self.folder, self.recursive, skip_dir=self.output_dir)

    def poll(self):
        """One scan. Processes every file that is new and finished. Returns the paths processed."""
        processed = []
        for path in self._scan():
            try:
                sig = signature(path)
            except OSError:  # deleted or moved between the scan and now
                continue
            if self.state["done"].get(path) == sig or sig[0] == 0:
                continue
            if self.pending.get(path) != sig:
                self.pending[path] = sig  # new or still growing: check again next time
                continue
            del self.pending[path]
            self.log(f"New recording: {path}")
            try:
                self.process(path)
            except Exception as e:  # keep watching
                self.log(f"Failed: {path}\n   {e}")
            # Marked done either way, so a broken file isn't retried forever; touch it to retry.
            self.state["done"][path] = sig
            self._save()
            processed.append(path)
        return processed

    def run(self, interval=10.0, sleep=time.sleep):
        self.log(f"Watching {self.folder}{' and its subfolders' if self.recursive else ''} "
                 f"every {interval:g}s. Press Ctrl+C to stop.")
        try:
            while True:
                self.poll()
                sleep(interval)
        except KeyboardInterrupt:
            self.log("Stopped watching.")
