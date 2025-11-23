import whisper


class WhisperASR:
    """
        ASR class for transcribing the user speech. 
    """
    def __init__(self, model_name: str = "base.en"):
        print(f"[ASR] Loading Whisper model '{model_name}' (CPU, English-only)...")
        self.model = whisper.load_model(model_name, device="cpu")

    def transcribe(self, wav_path: str) -> str:
        result = self.model.transcribe(
            wav_path,
            fp16=False,
            language="en",
            task="transcribe",
            temperature=0.0,
        )
        text = result.get("text", "").strip()
        print(f"[ASR] Transcribed: '{text}'")
        return text
