"""The transcription gate must notice omissions before a correctly recognized tail."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import wave

import pytest


@pytest.mark.parametrize("collapse,exit_code", [(False, 0), (True, 1)])
def test_first_window_omissions(tmp_path, monkeypatch, collapse, exit_code):
    path = Path(__file__).resolve().parents[3] / "benchmarks/reference/whisper/transcribe.py"
    spec = importlib.util.spec_from_file_location("whisper_transcribe", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    clips = [("a.wav", "Good morning"), ("b.wav", "See you")]
    for name, _ in clips:
        with wave.open(str(tmp_path / name), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(bytes(32000))
    corpus = tmp_path / "clips.json"
    corpus.write_text(json.dumps({"clips": [dict(file=n, reference=t) for n, t in clips]}))
    report = tmp_path / "report.json"
    hypotheses = iter(["Good morning", "See you"])

    def post(url, *, data, files, timeout):
        assert data["model"] == "whisper-test"
        with wave.open(io.BytesIO(files["file"][1]), "rb") as stream:
            if stream.getnframes() == 16000:
                text = next(hypotheses)
            else:
                assert stream.getnframes() == 31 * 16000
                # 24 one-second utterances, spaced 250 ms apart, fit in 30 seconds.
                text = "Good morning " * (1 if collapse else 24) + "See you"

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {"text": text}

        return Response()

    monkeypatch.setattr(bench.requests, "post", post)
    monkeypatch.setattr(sys, "argv", [str(path), "--manifest", str(corpus), "--out", str(report),
                                     "--model", "whisper-test", "--endpoint", "http://localhost/test"])
    assert bench.main() == exit_code
    result = json.loads(report.read_text())
    assert result["corpus_wer"] == 0
    assert result["boundary"]["exact_tail"]
    assert result["boundary"]["errors"] == (46 if collapse else 0)
