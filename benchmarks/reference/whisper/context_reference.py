"""Create FP32 cross-attention and logits fixtures for whisper-context-check."""
import argparse
from pathlib import Path
import wave

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.wav), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            parser.error("expected mono 16 kHz PCM16 WAV")
        samples = np.frombuffer(audio.readframes(audio.getnframes()), "<i2").astype("float32") / 32768
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=torch.float32).eval()
    inputs = processor(samples, sampling_rate=16000, return_tensors="pt").input_features
    with torch.inference_mode():
        encoder = model.model.encoder(inputs).last_hidden_state
        kv = [project(encoder) for layer in model.model.decoder.layers
              for project in (layer.encoder_attn.k_proj, layer.encoder_attn.v_proj)]
        torch.cat(kv, -1).numpy().astype("<f4").tofile(args.out / "cross.f32")
        ids = [50258] + [100 + (pos * 131) % 20000 for pos in range(1, 448)]
        logits = model(encoder_outputs=(encoder,), decoder_input_ids=torch.tensor([ids])).logits
        logits[0, [0, 127, 255, 447]].numpy().astype("<f4").tofile(args.out / "reference-logits.f32")


if __name__ == "__main__":
    main()
