import numpy as np
import pytest
from ukelele_chord.chroma_extractor import ChromaExtractor

def test_chroma_shape_and_range():
    sr = 44100
    extractor = ChromaExtractor(sample_rate=sr, n_fft=4096)
    audio = np.random.randn(4096).astype(np.float32)
    chroma = extractor.extract(audio)
    
    assert chroma.shape == (12,)
    assert np.all(chroma >= 0.0)

def test_chroma_c_major_triad():
    sr = 44100
    t = np.linspace(0, 4096 / sr, 4096, endpoint=False)
    
    # Frecuencias de triada de Do Mayor: C4 (261.63 Hz), E4 (329.63 Hz), G4 (392.00 Hz)
    f_c = 261.63
    f_e = 329.63
    f_g = 392.00
    
    # Onda combinada con un poco de armónicos
    signal = (
        np.sin(2 * np.pi * f_c * t) +
        np.sin(2 * np.pi * f_e * t) +
        np.sin(2 * np.pi * f_g * t)
    ).astype(np.float32)
    
    extractor = ChromaExtractor(sample_rate=sr, n_fft=4096)
    chroma = extractor.extract(signal)
    
    # Índices: C=0, E=4, G=7
    assert chroma[0] > 0.1, f"C (0) energy too low: {chroma[0]}"
    assert chroma[4] > 0.1, f"E (4) energy too low: {chroma[4]}"
    assert chroma[7] > 0.1, f"G (7) energy too low: {chroma[7]}"
    
    # Comprobar que C, E, G son mucho más prominentes que C# (1) o D# (3)
    assert chroma[0] > chroma[1] * 2
    assert chroma[4] > chroma[3] * 2

def test_chroma_silence_returns_zeros():
    sr = 44100
    extractor = ChromaExtractor(sample_rate=sr, n_fft=4096)
    silence = np.zeros(4096, dtype=np.float32)
    chroma = extractor.extract(silence)
    
    assert np.allclose(chroma, 0.0)
