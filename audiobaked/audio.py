"""Optional audio cleanup before transcription (--clean-audio).

An ffmpeg filter chain that helps Whisper on rough recordings: a high-pass
filter for rumble and hum, FFT noise reduction for steady background noise
(fans, AC, street), and loudness normalization so quiet speakers are heard.
The result is 16 kHz mono WAV, the format Whisper uses anyway. The duration
is unchanged, so every timestamp still matches the original media.
"""
import contextlib
import os
import shutil
import subprocess
import tempfile

FILTERS = {
    # Gentle: safe on most recordings.
    "light": "highpass=f=80,afftdn=nr=12:nf=-30:tn=1,loudnorm=I=-16:TP=-1.5:LRA=11",
    # For noisy rooms and phone calls: stronger denoise, speech band only, levels evened out.
    "strong": ("highpass=f=100,lowpass=f=8000,afftdn=nr=24:nf=-25:tn=1,"
               "dynaudnorm=f=150:g=15,loudnorm=I=-16:TP=-1.5:LRA=11"),
}


def clean_command(src, dest, level="light"):
    """level None: plain conversion to 16 kHz mono WAV, no filters."""
    if level is not None and level not in FILTERS:
        raise ValueError(f"Unknown cleanup level {level!r}. Choose from: {', '.join(FILTERS)}")
    filters = ["-af", FILTERS[level]] if level else []
    return ["ffmpeg", "-y", "-i", src, "-vn", *filters, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dest]


def listen_copy(src, dest):
    """A small mono AAC copy of src's audio (about 0.35 MB a minute), for the transcript editor."""
    tmp = dest + ".part.m4a"
    subprocess.run(["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-c:a", "aac", "-b:a", "48k", tmp],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.replace(tmp, dest)
    return dest


@contextlib.contextmanager
def cleaned(src, level="light", keep_as=None):
    """Yield a cleaned copy of src's audio, named like src (so outputs keep their names),
    in a temp folder that is deleted afterwards. keep_as: also copy it there."""
    tmp = tempfile.mkdtemp(prefix="audiobaked-clean-")
    try:
        dest = os.path.join(tmp, os.path.splitext(os.path.basename(src))[0] + ".wav")
        subprocess.run(clean_command(src, dest, level), check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if keep_as:
            shutil.copyfile(dest, keep_as)
        yield dest
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
