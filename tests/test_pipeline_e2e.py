import numpy as np
import time
import pytest
from ukelele_chord.chord_classifier import ChordClassifier
from ukelele_chord.audio_stream import AudioBuffer

def synthesize_triad(freqs, duration_sec, sr=44100):
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    sig = np.zeros_like(t)
    for f in freqs:
        sig += 0.3 * np.sin(2 * np.pi * f * t)
    return sig.astype(np.float32)

def test_full_pipeline_e2e():
    sr = 44100
    classifier = ChordClassifier(sample_rate=sr, n_fft=4096, noise_threshold_rms=0.01)
    
    # 1. Probar bloque de Silencio
    silence = np.zeros(4096, dtype=np.float32)
    res_silence = classifier.classify(silence)
    assert res_silence.is_silent is True
    assert res_silence.chord_code is None
    
    # 2. Probar acorde Do Mayor (C: C4=261.63, E4=329.63, G4=392.00)
    c_audio = synthesize_triad([261.63, 329.63, 392.00], 4096 / sr, sr=sr)
    res_c = classifier.classify(c_audio)
    assert res_c.is_silent is False
    assert res_c.chord_code == "C"
    assert "Do Mayor" in res_c.display_name
    assert res_c.confidence > 0.70
    
    # 3. Probar acorde Fa Mayor (F: F4=349.23, A4=440.00, C5=523.25)
    f_audio = synthesize_triad([349.23, 440.00, 523.25], 4096 / sr, sr=sr)
    res_f = classifier.classify(f_audio)
    assert res_f.is_silent is False
    assert res_f.chord_code == "F"
    assert "Fa Mayor" in res_f.display_name
    assert res_f.confidence > 0.70
    
    # 4. Probar rendimiento de procesamiento por frame (debe ser < 10 ms para garantizar tiempo real fluido)
    t0 = time.perf_counter()
    for _ in range(50):
        classifier.classify(c_audio)
    elapsed_avg = (time.perf_counter() - t0) / 50.0
    
    # 10 ms es el límite superior estricto; normalmente toma < 2 ms
    assert elapsed_avg < 0.010, f"Procesamiento demasiado lento: {elapsed_avg * 1000:.2f} ms"
