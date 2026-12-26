import numpy as np
import pytest
from ukelele_chord.chord_classifier import ChordClassifier

def test_decaying_chord_does_not_mutate():
    sr = 44100
    duration = 1.2
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # Simular Ukelele Sol Mayor (G) donde cuerdas freteadas mueren antes que la cuerda al aire
    decay_open = np.exp(-1.5 * t)
    decay_fretted = np.exp(-4.5 * t)
    
    # G4 (cuerda al aire), D4 (freteada), B4 (freteada)
    sig = (
        0.3 * decay_open * np.sin(2 * np.pi * 392.00 * t) +
        0.3 * decay_fretted * np.sin(2 * np.pi * 293.66 * t) +
        0.3 * decay_fretted * np.sin(2 * np.pi * 493.88 * t) +
        0.03 * decay_fretted * np.sin(2 * np.pi * 1481.6 * t) # armónico de B4 (F#6)
    ).astype(np.float32)
    
    classifier = ChordClassifier(sample_rate=sr, n_fft=4096, noise_threshold_rms=0.005)
    
    hop = 2048
    detected_chords = []
    
    for i in range(0, len(sig) - 4096, hop):
        block = sig[i : i + 4096]
        res = classifier.classify(block)
        if not res.is_silent and res.chord_code:
            detected_chords.append((res.chord_code, res.is_single_note))
            
    assert len(detected_chords) > 0
    
    # Verificar que NINGÚN cuadro decayente mutó a Maj7 ni a nota individual (punteo)
    for code, is_single in detected_chords:
        assert code == "G", f"El acorde mutó erróneamente a: {code}"
        assert not is_single, "El acorde mutó erróneamente a cuerda al aire"
