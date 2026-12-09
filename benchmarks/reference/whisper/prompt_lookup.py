"""Replay two-token suffix lookup on a Phlegm Whisper worker token trace.

Set PHLEGM_WHISPER_TRACE_TOKENS=1 for the profiled requests. Each window
starts with empty history. Calls saved assume a hypothetical parallel verifier.
"""
import argparse
import json
from pathlib import Path


def replay(tokens, suffix=2, depth=4):
    position = proposed = accepted = calls = 0
    while position < len(tokens):
        history = tokens[:position]
        draft = []
        for previous in range(position - suffix - 1, -1, -1):
            if history[previous:previous + suffix] == history[-suffix:]:
                draft = history[previous + suffix:previous + suffix + depth]
                break
        proposed += len(draft)
        matches = 0
        for actual, candidate in zip(tokens[position:], draft):
            if actual != candidate:
                break
            matches += 1
        accepted += matches
        calls += 1
        position += matches + 1
    return dict(tokens=len(tokens), proposed=proposed, accepted=accepted, ideal_verifier_calls=calls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    rows = [replay(list(map(int, line.split()[1:])))
            for line in args.trace.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.startswith("whisper_decode_tokens ")]
    if not rows:
        parser.error("no Phlegm window traces found")
    print(json.dumps({key: sum(row[key] for row in rows) for key in rows[0]}))
