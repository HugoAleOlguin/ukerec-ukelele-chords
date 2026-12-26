import numpy as np
import pytest
from ukelele_chord.audio_stream import AudioBuffer

def test_audio_buffer_accumulation():
    buf = AudioBuffer(target_size=4096)
    
    # Agregar bloques más chicos (ej. 1024 muestras)
    chunk1 = np.ones(1024, dtype=np.float32)
    chunk2 = np.ones(1024, dtype=np.float32) * 2
    
    buf.push(chunk1)
    assert not buf.is_ready()
    
    buf.push(chunk2)
    assert not buf.is_ready()
    
    # Agregar 2 chunks más para completar 4096
    buf.push(chunk1)
    buf.push(chunk2)
    assert buf.is_ready()
    
    data = buf.get_window()
    assert len(data) == 4096
    # Últimas 1024 deben ser chunk2 (2.0)
    assert np.allclose(data[-1024:], 2.0)
