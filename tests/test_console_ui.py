import pytest
from ukelele_chord.console_ui import format_vu_meter, format_chroma_bar
from ukelele_chord.chord_classifier import DetectionResult
import numpy as np

def test_vu_meter_formatting():
    bar = format_vu_meter(-20.0, width=20)
    assert len(bar) > 0
    assert "[" in bar and "]" in bar

def test_chroma_bar_formatting():
    chroma = np.zeros(12, dtype=np.float32)
    chroma[0] = 0.8 # Do
    chroma[4] = 0.7 # Mi
    chroma[7] = 0.6 # Sol
    line = format_chroma_bar(chroma)
    assert "Do" in line
    assert "Mi" in line
    assert "Sol" in line
