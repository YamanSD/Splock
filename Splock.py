import os
from typing import Dict, Tuple

import numpy as np
import torch


from helpers import *
from params import * 
from ASR import WhisperASR
from VoiceEncoder import ResemblyzerSpeaker
from SpoofDetector import AASISTSpoofDetector


class Splock:
    def __init__(self):
        self.asr = WhisperASR(model_name="base.en")
        self.sv = ResemblyzerSpeaker()
        self.spoof = AASISTSpoofDetector()
        self.store = UserStore()

    def add_user(self, uid: str, num_prompts: int = 5, seconds: float = 3.0):
        if self.store.has_user(uid):
            print(f"[ENROLL] Overwriting existing user '{uid}'")

        embeddings = []
        idx = 0

        while len(embeddings) < num_prompts:
            idx += 1
            prompt = generate_prompt()
            print(f"[ENROLL] Prompt {len(embeddings)+1}/{num_prompts}: {prompt}")
            input("Press Enter to record...")

            audio = record_audio(seconds)
            tmp = os.path.join(BASE_DIR, f"_enroll_{uid}_{idx}.wav")
            save_wav(audio, tmp)

            # ASR text check
            text = self.asr.transcribe(tmp)
            sim_text = normalized_levenshtein(prompt, text)
            print(f"[ENROLL] Text similarity: {sim_text:.3f}")
            if sim_text < TEXT_SIM_THRESHOLD:
                print("[ENROLL] Text mismatch; discarding sample.")
                os.remove(tmp)
                continue

            # Spoof check
            spoof_prob = self.spoof.score(tmp)
            if spoof_prob > SPOOF_THRESHOLD:
                print("[ENROLL] Spoof-like audio detected; discarding sample.")
                os.remove(tmp)
                continue

            # Speaker embedding
            emb = self.sv.embed(tmp)
            embeddings.append(emb)
            os.remove(tmp)
            print(f"[ENROLL] Accepted sample {len(embeddings)}/{num_prompts}.\n")

        if not embeddings:
            print("[ENROLL] Enrollment failed: no valid samples.")
            return

        mean_emb = torch.stack(embeddings).mean(dim=0)
        mean_emb = mean_emb / mean_emb.norm(p=2)
        self.store.set_emb(uid, mean_emb)
        print(f"[ENROLL] Enrollment completed for '{uid}'.")

    def authenticate(self, uid: str, num_prompts: int = 1, seconds: float = 5.0) -> Tuple[bool, Dict]:
        if not self.store.has_user(uid):
            print(f"[AUTH] User '{uid}' not found.")
            return False, {"reason": "unknown_user"}

        enroll_emb = self.store.get_emb(uid)

        sims = []
        text_sims = []
        spoof_probs = []

        for i in range(num_prompts):
            prompt = generate_prompt()
            print(f"[AUTH] Prompt {i+1}/{num_prompts}: {prompt}")
            input("Press Enter to record...")

            audio = record_audio(seconds)
            tmp = os.path.join(BASE_DIR, f"_auth_{uid}_{i}.wav")
            save_wav(audio, tmp)

            # ASR text check
            text = self.asr.transcribe(tmp)
            sim_text = normalized_levenshtein(prompt, text)
            print(f"[AUTH] Text similarity: {sim_text:.3f}")
            text_sims.append(sim_text)
            if sim_text < TEXT_SIM_THRESHOLD:
                print("[AUTH] Text mismatch; rejecting.")
                os.remove(tmp)
                return False, {"reason": "text_mismatch", "text_similarity": sim_text}

            # Spoof check
            spoof_prob = self.spoof.score(tmp)
            spoof_probs.append(spoof_prob)
            if spoof_prob > SPOOF_THRESHOLD:
                print("[AUTH] Spoof-like audio detected; rejecting.")
                os.remove(tmp)
                return False, {"reason": "spoof_detected", "spoof_probability": spoof_prob}

            # Speaker similarity
            emb = self.sv.embed(tmp)
            sim_v = ResemblyzerSpeaker.cosine(enroll_emb, emb)
            sims.append(sim_v)
            print(f"[AUTH] Speaker similarity: {sim_v:.3f}")
            os.remove(tmp)

        mean_sim = float(np.mean(sims))
        mean_text_sim = float(np.mean(text_sims)) if text_sims else 0.0
        mean_spoof = float(np.mean(spoof_probs)) if spoof_probs else 0.0

        accepted = mean_sim >= SPK_SIM_THRESHOLD
        print(f"[AUTH] Final similarity = {mean_sim:.3f} (threshold {SPK_SIM_THRESHOLD:.3f}).")
        if accepted:
            print(f"[AUTH] User '{uid}' ACCEPTED.")
        else:
            print(f"[AUTH] User '{uid}' REJECTED.")

        return accepted, {
            "accepted": accepted,
            "mean_speaker_similarity": mean_sim,
            "mean_text_similarity": mean_text_sim,
            "mean_spoof_probability": mean_spoof,
        }

    def remove_user(self, uid: str):
        if not self.store.has_user(uid):
            print(f"[REMOVE] User '{uid}' does not exist.")
            return
        self.store.remove_user(uid)
        print(f"[REMOVE] User '{uid}' removed.")
