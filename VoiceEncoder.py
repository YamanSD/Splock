import torch
from resemblyzer import VoiceEncoder, preprocess_wav


class ResemblyzerSpeaker:
    def __init__(self):
        print("[SV] Loading Resemblyzer VoiceEncoder (CPU)...")
        self.encoder = VoiceEncoder(device="cpu")

    def embed(self, wav_path: str) -> torch.Tensor:
        wav = preprocess_wav(wav_path)   # loads & resamples to 16 kHz mono
        emb_np = self.encoder.embed_utterance(wav)  # (dim,)
        emb = torch.tensor(emb_np, dtype=torch.float32)
        emb = emb / emb.norm(p=2)
        return emb

    @staticmethod
    def cosine(e1: torch.Tensor, e2: torch.Tensor) -> float:
        return torch.nn.functional.cosine_similarity(
            e1.unsqueeze(0), e2.unsqueeze(0)
        ).item()
