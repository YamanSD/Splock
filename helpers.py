"""
    General helpers.
"""

import json
import random

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
from typing import Dict, List

from params import * 


try:
    import Levenshtein

    def normalized_levenshtein(a: str, b: str) -> float:
        a = a.strip().lower()
        b = b.strip().lower()
        if not a and not b:
            return 1.0
        dist = Levenshtein.distance(a, b)
        return 1.0 - dist / max(len(a), len(b))
except ImportError:
    def normalized_levenshtein(a: str, b: str) -> float:
        a = a.strip().lower()
        b = b.strip().lower()
        if not a and not b:
            return 1.0
        dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
        for i in range(len(a) + 1):
            dp[i][0] = i
        for j in range(len(b) + 1):
            dp[0][j] = j
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                cost = 0 if a[i - 1] == b[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + cost,
                )
        dist = dp[len(a)][len(b)]
        return 1.0 - dist / max(len(a), len(b))


def generate_prompt(n: int = 4) -> str:
    return " ".join(random.sample(PROMPT_WORDS, n))

def record_audio(seconds: float = 5.0) -> np.ndarray:
    print(f"[REC] Recording {seconds:.1f} seconds...")
    audio = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    return audio.squeeze()  # (T,)

def save_wav(audio: np.ndarray, path: str):
    sf.write(path, audio, SR)
    print(f"[REC] Saved to {path}")



class UserStore:
    def __init__(self, path: str = USERS_DB_PATH):
        self.path = path
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                self.users: Dict[str, List[float]] = json.load(f)
        else:
            self.users = {}

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.users, f)
        os.replace(tmp, self.path)

    def list_users(self) -> List[str]:
        return list(self.users.keys())

    def has_user(self, uid: str) -> bool:
        return uid in self.users

    def get_emb(self, uid: str) -> torch.Tensor:
        return torch.tensor(self.users[uid], dtype=torch.float32)

    def set_emb(self, uid: str, emb: torch.Tensor):
        self.users[uid] = emb.detach().cpu().tolist()
        self._save()

    def remove_user(self, uid: str):
        if uid in self.users:
            del self.users[uid]
            self._save()

