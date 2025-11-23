import os
import sys

import torch
import torchaudio

from params import *


class AASISTSpoofDetector:
    def __init__(self):
        aasist3_path = os.path.join(BASE_DIR, "AASIST3")
        if not os.path.isdir(aasist3_path):
            print("[SPOOF] WARNING: AASIST3 repo not found; spoof detection disabled.")
            self.enabled = False
            return

        print("[SPOOF] Loading AASIST3 model from Hugging Face (MTUCI/AASIST3)...")
        if aasist3_path not in sys.path:
            sys.path.append(aasist3_path)

        from model import aasist3

        self.model = aasist3.from_pretrained("MTUCI/AASIST3")
        self.model.eval()
        self.enabled = True

    def score(self, wav_path: str) -> float:
        """
        Returns spoof probability in [0, 1].
        Higher = more likely spoof.
        """
        if not self.enabled:
            return 0.0  # neutral

        audio, sr = torchaudio.load(wav_path)  # shape (1, T) or (C, T)
        if sr != 16000:
            audio = torchaudio.transforms.Resample(sr, 16000)(audio)
        # Ensure mono
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)

        # Pad or truncate to 64600 samples (~4s), per AASIST3 README
        target_len = 64600
        if audio.shape[1] < target_len:
            audio = torch.nn.functional.pad(audio, (0, target_len - audio.shape[1]))
        else:
            audio = audio[:, :target_len]

        with torch.no_grad():
            output = self.model(audio)          # [1, 2] logits
            probs = torch.softmax(output, dim=1)
            spoof_prob = probs[0, 1].item()     # class 1 = spoof

        print(f"[SPOOF] Spoof probability: {spoof_prob:.3f}")
        return spoof_prob
