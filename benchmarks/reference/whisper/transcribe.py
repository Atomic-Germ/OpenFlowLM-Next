"""Score an ASR endpoint on a clips.json corpus and across Whisper's 30 s window.

The input manifest contains a "clips" list with "file" (16 kHz mono PCM16 WAV)
and "reference" (English text) per clip. The boundary case repeats the first
utterance to fill the first window and starts the last utterance at sample
480000. The boundary check requires the final utterance and scores the full
recording against the word-error count on the same utterances in isolation.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import time
import wave

import requests


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower().replace("’", "'"))


def distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        row = [i]
        for j, actual in enumerate(hypothesis, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (expected != actual)))
        previous = row
    return previous[-1]


def pcm(wav):
    with wave.open(io.BytesIO(wav), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError("expected mono 16 kHz PCM16 WAV")
        data = audio.readframes(audio.getnframes())
        if not data or len(data) != 2 * audio.getnframes():
            raise ValueError("empty or truncated WAV")
        return data


def boundary_case(first, last):
    start, end = pcm(first), pcm(last)
    window = 30 * 16000 * 2
    if len(start) > window:
        raise ValueError("first utterance must fit in 30 s")
    gap = bytes(8000)  # 250 ms between utterances
    repeats = (window + len(gap)) // (len(start) + len(gap))
    samples = gap.join([start] * repeats).ljust(window, b"\0") + end
    result = io.BytesIO()
    with wave.open(result, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(samples)
    return result.getvalue(), repeats


def score(endpoint, model, wav, reference):
    expected = words(reference)
    if not expected:
        raise ValueError("empty English reference")
    seconds = len(pcm(wav)) / 32000
    start = time.perf_counter()
    response = requests.post(endpoint, data={"model": model},
                             files={"file": ("clip.wav", wav, "audio/wav")}, timeout=(5, 180))
    elapsed = time.perf_counter() - start
    response.raise_for_status()
    text = response.json()["text"]
    return dict(text=text, reference=reference, audio_sha256=hashlib.sha256(wav).hexdigest(),
                seconds=seconds, http_seconds=elapsed, rtf=elapsed / seconds,
                errors=distance(expected, words(text)), reference_words=len(expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="full transcription endpoint URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    clips = json.loads(args.manifest.read_text(encoding="utf-8"))["clips"]
    if len(clips) < 2 or words(clips[0]["reference"]) == words(clips[-1]["reference"]):
        parser.error("boundary check needs distinct first and last utterances")
    rows = []
    for clip in clips:
        wav = (args.manifest.parent / clip["file"]).read_bytes()
        rows.append(dict(file=clip["file"], **score(args.endpoint, args.model, wav, clip["reference"])))
    first, last = [(args.manifest.parent / clip["file"]).read_bytes() for clip in (clips[0], clips[-1])]
    composite, repeats = boundary_case(first, last)
    tail = clips[-1]["reference"]
    result = score(args.endpoint, args.model, composite, " ".join([clips[0]["reference"]] * repeats + [tail]))
    result["exact_tail"] = words(result["text"])[-len(words(tail)):] == words(tail)
    result["isolated_word_errors"] = repeats * rows[0]["errors"] + rows[-1]["errors"]
    result["passes"] = result["exact_tail"] and result["errors"] <= result["isolated_word_errors"]
    errors = sum(row["errors"] for row in rows)
    count = sum(row["reference_words"] for row in rows)
    report = dict(model=args.model, endpoint=args.endpoint, clips=rows, word_errors=errors,
                  reference_words=count, corpus_wer=errors / count, boundary=result)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{errors}/{count} word errors. Across 30 s: {result['errors']} errors "
          f"(isolated baseline {result['isolated_word_errors']}), tail match {result['exact_tail']}.")
    return 0 if result["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
