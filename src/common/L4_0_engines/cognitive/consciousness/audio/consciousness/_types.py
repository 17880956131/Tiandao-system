from dataclasses import dataclass


@dataclass
class AudioEpochResult:
    epoch: int
    recon_train: float
    recon_val: float
    verification_consistency: float
    verification_passed: bool
    coherence: float
    entropy: float
    voice_embed_energy: float
    elapsed_s: float
