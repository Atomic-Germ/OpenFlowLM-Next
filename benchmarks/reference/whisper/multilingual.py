"""Score pinned MINDS-14 clips with original audio and seeded 15 dB noise."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import re
import subprocess
import unicodedata
import wave

import numpy as np
import pyarrow.parquet as parquet
import requests

from transcribe import distance


LOCALES = ('de-DE', 'es-ES', 'fr-FR')
SAMPLES = 12
SEED = 18003
SNR_DB = 15
SAMPLE_RATE = 16000


def words(text):
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", unicodedata.normalize('NFKC', text).casefold().replace('’', "'"))


def decode(audio):
    pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', 'pipe:0', '-ac', '1', '-ar', str(SAMPLE_RATE),
                                   '-f', 's16le', 'pipe:1'], input=audio, timeout=30)
    return np.frombuffer(pcm, dtype='<i2').astype(np.float64)


def wav(signal):
    result = io.BytesIO()
    with wave.open(result, 'wb') as out:
        out.setparams((1, 2, SAMPLE_RATE, 0, 'NONE', ''))
        out.writeframes(np.rint(signal).astype('<i2').tobytes())
    return result.getvalue()


def audio_pair(audio, rng):
    clean = decode(audio)
    signal_energy = np.dot(clean, clean)
    if not signal_energy:
        raise ValueError('MINDS-14 fixture is silent')
    noise = rng.standard_normal(len(clean))
    noise *= (signal_energy / np.dot(noise, noise) / 10**(SNR_DB / 10))**0.5
    mixed = clean + noise
    # Apply one gain to both versions to prevent clipping without adding a level difference.
    gain = min(1.0, 32767 / max(np.abs(clean).max(), np.abs(mixed).max()))
    return {'original': wav(clean * gain), 'noise': wav(mixed * gain)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='directory of locale-named MINDS-14 parquet files')
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    selection = random.Random(SEED)
    noise = np.random.default_rng(SEED)
    files = {}
    samples = []
    results = {}
    with requests.Session() as connection:
        for locale in LOCALES:
            path = args.data / f'{locale}.parquet'
            with path.open('rb') as stream:
                files[locale] = hashlib.file_digest(stream, 'sha256').hexdigest()
            rows = parquet.read_table(path, columns=['audio', 'transcription']).to_pylist()
            totals = {name: {'errors': 0, 'words': 0} for name in ('original', 'noise')}
            for index in sorted(selection.sample(range(len(rows)), SAMPLES)):
                row = rows[index]
                expected = words(row['transcription'])
                if not expected:
                    raise ValueError(f'empty reference for {locale} row {index}')
                for name, recording in audio_pair(row['audio']['bytes'], noise).items():
                    response = connection.post(args.endpoint, data={'model': args.model, 'language': locale[:2]},
                                               files={'file': ('clip.wav', recording, 'audio/wav')},
                                               timeout=(5, 120))
                    response.raise_for_status()
                    text = response.json()['text']
                    errors = distance(expected, words(text))
                    totals[name]['errors'] += errors
                    totals[name]['words'] += len(expected)
                    samples.append(dict(locale=locale, row=index, condition=name, reference=row['transcription'],
                                        text=text, errors=errors, words=len(expected),
                                        audio_sha256=hashlib.sha256(recording).hexdigest()))
            for counts in totals.values():
                counts['wer'] = counts['errors'] / counts['words']
            results[locale] = totals
            print(locale, totals, flush=True)

    report = dict(model=args.model, dataset_sha256=files, seed=SEED, noise_snr_db=SNR_DB,
                  clips_per_locale=SAMPLES, results=results, samples=samples)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
