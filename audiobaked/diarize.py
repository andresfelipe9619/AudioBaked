"""Speaker diarization with pyannote, for transcribers without WhisperX (transcribe_mlx.py).

pyannote finds who speaks when; each transcript segment then gets the
speaker it overlaps most. Labels are renumbered in order of appearance
(SPEAKER_00 is the first voice heard), as speakers.py expects.

Needs pyannote.audio, an HF_TOKEN, and the model's user conditions accepted
on Hugging Face.
"""
MODELS = ("pyannote/speaker-diarization-community-1", "pyannote/speaker-diarization-3.1")


def best_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"  # Apple Silicon GPU
    return "cpu"


def load_pipeline(token, device=None):
    import torch
    from pyannote.audio import Pipeline

    errors = []
    for name in MODELS:
        try:
            try:
                pipeline = Pipeline.from_pretrained(name, token=token)
            except TypeError:  # pyannote.audio < 4
                pipeline = Pipeline.from_pretrained(name, use_auth_token=token)
        except Exception as e:  # gated, missing, or not supported by this version
            errors.append(f"{name}: {e}")
            continue
        if pipeline is not None:
            pipeline.to(torch.device(device or best_device()))
            return pipeline
        errors.append(f"{name}: could not be loaded (accept its conditions on huggingface.co?)")
    raise RuntimeError("No diarization model could be loaded.\n  " + "\n  ".join(errors))


def speaker_turns(pipeline, audio_path, **hints):
    """[(start, end, label)] from a pyannote pipeline run."""
    output = pipeline(audio_path, **{k: v for k, v in hints.items() if v})
    annotation = getattr(output, "speaker_diarization", output)  # pyannote 4 wraps the annotation
    return [(float(turn.start), float(turn.end), str(label))
            for turn, _, label in annotation.itertracks(yield_label=True)]


def assign_speakers(segments, turns):
    """Copy of segments with "speaker" set by largest overlap, renumbered by first appearance.
    Segments that overlap no turn get the nearest turn's speaker."""
    if not turns:
        return [dict(s, speaker="SPEAKER_UNKNOWN") for s in segments]
    out, order = [], {}
    for seg in segments:
        start, end = float(seg["start"]), float(seg["end"])
        overlap = {}
        for a, b, label in turns:
            shared = min(end, b) - max(start, a)
            if shared > 0:
                overlap[label] = overlap.get(label, 0.0) + shared
        if overlap:
            label = max(overlap, key=overlap.get)
        else:
            mid = (start + end) / 2
            label = min(turns, key=lambda t: min(abs(mid - t[0]), abs(mid - t[1])))[2]
        if label not in order:
            order[label] = f"SPEAKER_{len(order):02}"
        out.append(dict(seg, speaker=order[label]))
    return out
