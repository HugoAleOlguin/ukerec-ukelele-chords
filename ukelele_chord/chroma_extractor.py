import numpy as np

class ChromaExtractor:
    """
    Extractor de vector cromático (12 clases de tono) en tiempo real
    utilizando interpolación parabólica de picos espectrales (Spectral Peak Picking).
    
    Elimina el leakage de los bins de la FFT y ofrece una resolución de frecuencia
    musical de alta precisión para instrumentos acústicos como el ukelele.
    """
    def __init__(
        self,
        sample_rate: int = 44100,
        n_fft: int = 4096,
        f_min: float = 160.0,
        f_max: float = 3000.0,
        peak_threshold_factor: float = 0.008,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.f_min = f_min
        self.f_max = f_max
        self.peak_threshold_factor = peak_threshold_factor
        self.window = np.hanning(n_fft).astype(np.float32)

    def extract(self, audio_block: np.ndarray) -> np.ndarray:
        """
        Calcula el vector de cromas normalizado (12 clases de tono) de un bloque de audio.
        """
        if len(audio_block) < self.n_fft:
            padded = np.zeros(self.n_fft, dtype=np.float32)
            padded[:len(audio_block)] = audio_block
            audio_block = padded
        elif len(audio_block) > self.n_fft:
            audio_block = audio_block[:self.n_fft]

        # Verificar si hay silencio absoluto o energía muy baja
        rms = float(np.sqrt(np.mean(audio_block ** 2)))
        if rms < 1e-5:
            return np.zeros(12, dtype=np.float32)

        # Ventana de Hann y espectro de magnitud
        windowed = audio_block * self.window
        spec = np.abs(np.fft.rfft(windowed))

        max_mag = float(np.max(spec))
        if max_mag < 1e-4:
            return np.zeros(12, dtype=np.float32)

        # Umbral adaptativo para considerar un pico relevante
        peak_threshold = max_mag * self.peak_threshold_factor
        chroma = np.zeros(12, dtype=np.float32)

        # Detección de picos locales e interpolación parabólica
        n_bins = len(spec)
        for k in range(2, n_bins - 2):
            beta = spec[k]
            if beta > peak_threshold and beta > spec[k - 1] and beta > spec[k + 1]:
                alpha = spec[k - 1]
                gamma = spec[k + 1]
                denom = alpha - 2.0 * beta + gamma
                if abs(denom) > 1e-12:
                    delta = 0.5 * (alpha - gamma) / denom
                else:
                    delta = 0.0

                # Frecuencia exacta corregida por el desplazamiento cuadrático
                k_star = k + delta
                f_star = k_star * self.sample_rate / self.n_fft

                if self.f_min <= f_star <= self.f_max:
                    # Magnitud interpolada en el vértice de la parábola
                    mag_star = beta - 0.25 * (alpha - gamma) * delta
                    
                    # Convertir a número de nota MIDI
                    midi_note = 69.0 + 12.0 * np.log2(f_star / 440.0)
                    pc_float = midi_note % 12.0
                    nearest_pc = int(round(pc_float)) % 12
                    
                    # Distancia al centro del semitono (-0.5 a +0.5)
                    diff = abs(pc_float - round(pc_float))
                    if diff < 0.48:
                        # Ponderación gaussiana de afinación tolerante con ukeleles acústicos
                        tuning_weight = np.exp(-0.5 * (diff / 0.28) ** 2)
                        chroma[nearest_pc] += float(mag_star * tuning_weight)

        # Normalizar vector L2
        norm = float(np.linalg.norm(chroma))
        if norm > 1e-6:
            chroma /= norm
        else:
            chroma = np.zeros(12, dtype=np.float32)

        return chroma.astype(np.float32)
