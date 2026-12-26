import numpy as np
import pytest
from ukelele_chord.chord_classifier import ChordClassifier, DetectionResult

def generate_tone(freqs, duration=0.1, sr=44100, amplitude=0.5):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = np.zeros_like(t)
    for f in freqs:
        signal += amplitude * np.sin(2 * np.pi * f * t)
    return signal.astype(np.float32)

def test_classifier_silence():
    classifier = ChordClassifier(noise_threshold_rms=0.005)
    silence = np.zeros(4096, dtype=np.float32)
    result = classifier.classify(silence)
    
    assert isinstance(result, DetectionResult)
    assert result.is_silent is True
    assert result.chord_code is None
    assert result.confidence == 0.0

def test_classifier_c_major():
    sr = 44100
    classifier = ChordClassifier(sample_rate=sr, n_fft=4096, min_confidence=0.60)
    # Acorde Do Mayor: C4 (261.63), E4 (329.63), G4 (392.00)
    audio = generate_tone([261.63, 329.63, 392.00], duration=4096 / sr, sr=sr)
    result = classifier.classify(audio)
    
    assert result.is_silent is False
    assert result.chord_code == "C"
    assert "Do Mayor" in result.display_name
    assert result.confidence >= 0.70
    assert "Do" in result.detected_notes_es
    assert "Mi" in result.detected_notes_es
    assert "Sol" in result.detected_notes_es

def test_classifier_a_minor():
    sr = 44100
    classifier = ChordClassifier(sample_rate=sr, n_fft=4096, min_confidence=0.60)
    # Acorde La menor: A4 (440.00), C5 (523.25), E5 (659.25)
    audio = generate_tone([440.00, 523.25, 659.25], duration=4096 / sr, sr=sr)
    result = classifier.classify(audio)
    
    assert result.is_silent is False
    assert result.chord_code == "Am"
    assert "La menor" in result.display_name
    assert result.confidence >= 0.70
    assert "La" in result.detected_notes_es

def test_classifier_g_major():
    sr = 44100
    classifier = ChordClassifier(sample_rate=sr, n_fft=4096, min_confidence=0.60)
    # Acorde Sol Mayor: G4 (392.00), B4 (493.88), D5 (587.33)
    audio = generate_tone([392.00, 493.88, 587.33], duration=4096 / sr, sr=sr)
    result = classifier.classify(audio)
    
    assert result.is_silent is False
    assert result.chord_code == "G"
    assert "Sol Mayor" in result.display_name
    assert result.confidence >= 0.70

def test_classifier_single_note_picking():
    sr = 44100
    classifier = ChordClassifier(sample_rate=sr, n_fft=4096, min_confidence=0.50)
    # Punteo de cuerda 1 suelta: La4 (440.00 Hz)
    audio = generate_tone([440.00], duration=4096 / sr, sr=sr)
    result = classifier.classify(audio)
    
    assert result.is_silent is False
    assert result.is_single_note is True
    assert "La" in result.display_name
    assert "La" in result.detected_notes_es
