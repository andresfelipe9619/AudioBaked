"""Watch-folder mode (--watch)."""
import json
import os

import pytest

from audiobaked import main, watch


def touch(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def test_scan_filters(tmp_path):
    for name in ("a.mp4", "b.M4A", ".hidden.mp4", "notes.txt", "sub/c.wav", "out/d.mp3", ".cache/e.mp3"):
        touch(str(tmp_path / name))
    names = lambda paths: [os.path.relpath(p, tmp_path) for p in paths]
    assert names(watch.scan(str(tmp_path))) == ["a.mp4", "b.M4A"]
    assert names(watch.scan(str(tmp_path), recursive=True, skip_dir=str(tmp_path / "out"))) == \
        ["a.mp4", "b.M4A", os.path.join("sub", "c.wav")]


def test_waits_until_finished_then_processes_once(tmp_path):
    folder, out = tmp_path / "in", tmp_path / "out"
    touch(str(folder / "old.mp4"))
    seen = []
    w = watch.Watcher(str(folder), str(out), seen.append, log=lambda m: None)
    assert w.poll() == []                       # old.mp4 was there before: only noted

    new = folder / "call.m4a"
    touch(str(new), b"1")
    assert w.poll() == []                       # first sight: wait
    touch(str(new), b"12")                      # still growing
    os.utime(new, (1, 1))
    assert w.poll() == []
    assert w.poll() == [str(new)] and seen == [str(new)]   # unchanged since the last scan
    assert w.poll() == []                       # done: not again

    # A restart remembers it; a changed file is processed again.
    seen.clear()
    w2 = watch.Watcher(str(folder), str(out), seen.append, log=lambda m: None)
    assert w2.poll() == [] and w2.poll() == []
    touch(str(new), b"123")
    w2.poll(), w2.poll()
    assert seen == [str(new)]
    assert str(new) in json.loads((out / watch.STATE_FILE).read_text())["done"]


def test_existing_and_failures(tmp_path):
    folder, out = tmp_path / "in", tmp_path / "out"
    touch(str(folder / "old.mp4"))
    logs = []

    def boom(path):
        raise RuntimeError("bad file")

    w = watch.Watcher(str(folder), str(out), boom, existing=True, log=logs.append)
    w.poll()
    assert w.poll() == [str(folder / "old.mp4")]
    assert any("bad file" in m for m in logs)
    assert w.poll() == []  # not retried forever


def test_run_stops_on_ctrl_c(tmp_path):
    w = watch.Watcher(str(tmp_path), str(tmp_path / "out"), lambda p: None, log=lambda m: None)

    def sleep(seconds):
        raise KeyboardInterrupt

    w.run(interval=5, sleep=sleep)  # returns instead of raising


def test_cli(tmp_path, monkeypatch, capsys):
    calls = {}

    class FakeWatcher:
        def __init__(self, folder, output_dir, process, recursive, existing, log):
            calls.update(folder=folder, output_dir=output_dir, recursive=recursive, existing=existing)
            self.process = process

        def run(self, interval):
            calls["interval"] = interval

    monkeypatch.setattr(main.watch_lib, "Watcher", FakeWatcher)
    monkeypatch.setattr("sys.argv", ["audiobaked", "--watch", str(tmp_path), "--watch-interval", "30",
                                     "--watch-recursive", "--export-only", "--output-dir", str(tmp_path / "o")])
    main.main()
    assert calls == {"folder": str(tmp_path), "output_dir": str(tmp_path / "o"), "recursive": True,
                     "existing": False, "interval": 30.0}

    for argv, message in ((["x.mp4", "--watch", str(tmp_path)], "takes no files"),
                          (["--watch", str(tmp_path / "nope")], "not a folder"),
                          (["--watch", str(tmp_path), "--watch-interval", "0"], "at least 1")):
        monkeypatch.setattr("sys.argv", ["audiobaked"] + argv)
        with pytest.raises(SystemExit):
            main.main()
        assert message in capsys.readouterr().err


def test_output_name_and_link(tmp_path):
    root = tmp_path / "Zoom"
    rec = root / "2024-05-02 Standup" / "zoom_0.mp4"
    touch(str(rec), b"video")
    assert watch.output_name(str(root / "top.mp4"), str(root)) is None
    assert watch.output_name(str(rec), str(root)) == "2024-05-02 Standup_zoom_0"
    with watch.named(str(rec), "2024-05-02 Standup_zoom_0") as path:
        assert os.path.basename(path) == "2024-05-02 Standup_zoom_0.mp4"
        assert open(path, "rb").read() == b"video"
        tmp = os.path.dirname(path)
    assert not os.path.exists(tmp) and rec.exists()
    with watch.named(str(rec), None) as path:
        assert path == str(rec)


def test_cli_recursive_names_outputs_after_folders(tmp_path, monkeypatch):
    root = tmp_path / "Zoom"
    touch(str(root / "Mon" / "zoom_0.mp4"))
    touch(str(root / "Tue" / "zoom_0.mp4"))
    seen = []
    monkeypatch.setattr(main, "process_file", lambda path, args: seen.append(os.path.basename(path)))

    class OnePoll(watch.Watcher):
        def run(self, interval):
            self.poll()
            self.poll()

    monkeypatch.setattr(main.watch_lib, "Watcher", OnePoll)
    monkeypatch.setattr("sys.argv", ["audiobaked", "--watch", str(root), "--watch-recursive", "--watch-existing",
                                     "--export-only", "--output-dir", str(tmp_path / "out")])
    main.main()
    assert seen == ["Mon_zoom_0.mp4", "Tue_zoom_0.mp4"]
