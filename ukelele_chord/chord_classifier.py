from dataclasses import dataclass, field
import numpy as np
from typing import Optional, List

from ukelele_chord.chord_definitions import (
    CHORD_TEMPLATES,
    INDEX_TO_NOTE_ES,
    INDEX_TO_NOTE_EN,
)
from ukelele_chord.chroma_extractor import ChromaExtractor


@dataclass
class DetectionResult:
    is_silent: bool
    rms_db: float
    rms: float
    chord_code: Optional[str] = None
    display_name: Optional[str] = None
    name_es: Optional[str] = None
    confidence: float = 0.0
    detected_notes_es: List[str] = field(default_factory=list)
    detected_notes_en: List[str] = field(default_factory=list)
    chroma: np.ndarray = field(default_factory=lambda: np.zeros(12, dtype=np.float32))
    is_single_note: bool = False


class ChordClassifier:
    """
    Clasificador en tiempo real para Ukelele con máquina de estados Onset & Sustain-Lock:
    - Onset Locking: Bloquea el acorde en el ataque inicial (donde todas las cuerdas suenan nítidas).
    - Decay Protection: Mientras el acorde decae, impide que la muerte prematura de cuerdas freteadas
      lo transforme erróneamente en una 7ma espuria o en una cuerda al aire solitaria.
    - Prioridad de Tríadas: Exige presencia real de la 7ma nota para acordes 7/Maj7.
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        n_fft: int = 4096,
        noise_threshold_rms: float = 0.008,
        min_confidence: float = 0.62,
        sustain_hold_frames: int = 24,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.noise_threshold_rms = noise_threshold_rms
        self.min_confidence = min_confidence
        self.sustain_hold_frames = sustain_hold_frames
        self.extractor = ChromaExtractor(sample_rate=sample_rate, n_fft=n_fft)

        self._state: str = "IDLE"  # "IDLE" o "SUSTAIN"
        self._locked_result: Optional[DetectionResult] = None
        self._prev_rms: float = 0.0
        self._silence_frames: int = 0
        self._peak_rms: float = 0.0
        self._smoothed_chroma: Optional[np.ndarray] = None
        self._noise_floor = noise_threshold_rms

    def calculate_metrics(self, audio_block: np.ndarray) -> tuple[float, float, float]:
        """Calcula el valor RMS, dBFS y el pico máximo del bloque."""
        rms = float(np.sqrt(np.mean(audio_block ** 2)))
        db = 20.0 * np.log10(max(rms, 1e-6))
        peak = float(np.max(np.abs(audio_block))) if len(audio_block) > 0 else 0.0
        return rms, db, peak

    def reset_smoothing(self):
        """Reinicia el estado y el buffer de suavizado temporal."""
        self._smoothed_chroma = None
        self._locked_result = None
        self._state = "IDLE"
        self._prev_rms = 0.0
        self._silence_frames = 0
        self._peak_rms = 0.0

    def classify(self, audio_block: np.ndarray) -> DetectionResult:
        """
        Analiza un bloque de audio PCM con bloqueo de ataque y protección de decaimiento.
        """
        rms, db, peak = self.calculate_metrics(audio_block)

        # Seguimiento suave del piso de ruido ambiente
        if rms < self._noise_floor * 1.5:
            self._noise_floor = 0.96 * self._noise_floor + 0.04 * rms

        effective_threshold = max(self.noise_threshold_rms, self._noise_floor * 1.6)

        # 1. Comprobar si hay silencio real
        if rms < effective_threshold and peak < effective_threshold * 1.8:
            self._silence_frames += 1
            if self._silence_frames > 6 or self._locked_result is None:
                self._state = "IDLE"
                self._locked_result = None
                self._smoothed_chroma = None
                self._prev_rms = rms
                return DetectionResult(
                    is_silent=True,
                    rms_db=db,
                    rms=rms,
                    chroma=np.zeros(12, dtype=np.float32),
                )
            else:
                # Mantener suavemente durante los últimos milisegundos de caída
                prev = self._locked_result
                return DetectionResult(
                    is_silent=False,
                    rms_db=db,
                    rms=rms,
                    chord_code=prev.chord_code,
                    display_name=prev.display_name,
                    name_es=prev.name_es,
                    confidence=max(0.1, prev.confidence * 0.90),
                    detected_notes_es=prev.detected_notes_es,
                    detected_notes_en=prev.detected_notes_en,
                    chroma=prev.chroma,
                    is_single_note=prev.is_single_note,
                )

        self._silence_frames = 0

        raw_chroma = self.extractor.extract(audio_block)
        chroma_norm = float(np.linalg.norm(raw_chroma))

        if chroma_norm < 1e-5:
            return DetectionResult(is_silent=True, rms_db=db, rms=rms, chroma=raw_chroma)

        # Filtro de contraste espectral contra ventiladores y ruido difuso
        chroma_std = float(np.std(raw_chroma))
        chroma_max = float(np.max(raw_chroma))
        chroma_mean = float(np.mean(raw_chroma))
        contrast = chroma_max / max(chroma_mean, 1e-6)

        if contrast < 2.3 or chroma_std < 0.12:
            return DetectionResult(is_silent=True, rms_db=db, rms=rms, chroma=raw_chroma)

        # 2. Detección de nuevo ataque (Onset) o cambio de acorde
        chord_changed = False
        if self._locked_result is not None:
            chroma_similarity = float(np.dot(raw_chroma, self._locked_result.chroma))
            if chroma_similarity < 0.55:
                chord_changed = True

        is_new_attack = (
            (self._state == "IDLE")
            or (rms > self._prev_rms * 1.25 and rms > effective_threshold * 1.35)
            or chord_changed
        )
        self._prev_rms = rms

        # 3. PROTECCIÓN DE DECAIMIENTO (Sustain Lock)
        # Si NO es un nuevo acorde y el volumen decae naturalmente,
        # mantenemos el acorde bloqueado para que los armónicos y cuerdas al aire
        # no muten el acorde a 7ma ni a punteo solitario.
        if not is_new_attack and self._state == "SUSTAIN" and self._locked_result is not None:
            prev = self._locked_result
            decay_ratio = min(1.0, max(0.4, rms / max(self._peak_rms, 1e-4)))
            return DetectionResult(
                is_silent=False,
                rms_db=db,
                rms=rms,
                chord_code=prev.chord_code,
                display_name=prev.display_name,
                name_es=prev.name_es,
                confidence=prev.confidence * decay_ratio,
                detected_notes_es=prev.detected_notes_es,
                detected_notes_en=prev.detected_notes_en,
                chroma=prev.chroma,
                is_single_note=prev.is_single_note,
            )

        # Suavizado de croma
        if self._smoothed_chroma is None or float(np.dot(raw_chroma, self._smoothed_chroma)) < 0.55:
            self._smoothed_chroma = raw_chroma.copy()
        else:
            self._smoothed_chroma = 0.6 * self._smoothed_chroma + 0.4 * raw_chroma

        chroma = self._smoothed_chroma / max(float(np.linalg.norm(self._smoothed_chroma)), 1e-6)

        # Identificar notas activas
        max_chroma = float(np.max(chroma))
        detected_indices = [
            i for i, val in enumerate(chroma) if val >= max_chroma * 0.30 and val > 0.18
        ]
        detected_notes_es = [INDEX_TO_NOTE_ES[i] for i in detected_indices]
        detected_notes_en = [INDEX_TO_NOTE_EN[i] for i in detected_indices]

        # 5. PUNTEO / NOTA INDIVIDUAL (solo en ataque inicial deliberado con una sola nota)
        chroma_sum = float(np.sum(chroma))
        top_idx = int(np.argmax(chroma))
        top_ratio = float(chroma[top_idx]) / max(chroma_sum, 1e-6)

        if len(detected_indices) <= 2 and top_ratio >= 0.58:
            note_es = INDEX_TO_NOTE_ES[top_idx]
            note_en = INDEX_TO_NOTE_EN[top_idx]
            result = DetectionResult(
                is_silent=False,
                rms_db=db,
                rms=rms,
                chord_code=note_en,
                display_name=f"Nota: {note_es} ({note_en})",
                name_es=f"Nota {note_es}",
                confidence=min(1.0, top_ratio),
                detected_notes_es=[note_es],
                detected_notes_en=[note_en],
                chroma=chroma,
                is_single_note=True,
            )
            self._locked_result = result
            self._state = "SUSTAIN"
            self._peak_rms = rms
            return result

        # 6. ACORDES / RASGUEOS (Triadas y tétradas)
        best_chord = None
        best_score = -1.0

        for chord_code, info in CHORD_TEMPLATES.items():
            template = info["vector"]
            similarity = float(np.dot(chroma, template))

            # Penalización para notas fuera del acorde
            penalty = 0.0
            for i in range(12):
                if i not in info["notes_indices"]:
                    penalty += float(chroma[i] * 0.18)

            score = max(0.0, similarity - penalty)

            # Prioridad de Tríada sobre 7mas (Anti-Gmaj7 espurio por armónicos)
            # Para que gane un acorde de 7ma, la 7ma nota debe estar claramente presente (>0.28)
            if info["quality"] in ("7", "maj7", "m7"):
                seventh_idx = info["notes_indices"][-1]
                if seventh_idx not in detected_indices or chroma[seventh_idx] < 0.28:
                    score -= 0.16
            else:
                score += 0.04

            if score > best_score:
                best_score = score
                best_chord = chord_code

        # Validar umbral de confianza mínimo
        if best_chord is not None and best_score >= self.min_confidence:
            info = CHORD_TEMPLATES[best_chord]
            result = DetectionResult(
                is_silent=False,
                rms_db=db,
                rms=rms,
                chord_code=best_chord,
                display_name=info["display_name"],
                name_es=info["name_es"],
                confidence=min(1.0, best_score),
                detected_notes_es=detected_notes_es,
                detected_notes_en=detected_notes_en,
                chroma=chroma,
                is_single_note=False,
            )
            self._locked_result = result
            self._state = "SUSTAIN"
            self._peak_rms = rms
            return result

        # Si hay sonido pero aún no conforma un acorde nítido
        return DetectionResult(
            is_silent=False,
            rms_db=db,
            rms=rms,
            chord_code=None,
            display_name="Escuchando cuerdas...",
            name_es=None,
            confidence=max(0.0, best_score),
            detected_notes_es=detected_notes_es,
            detected_notes_en=detected_notes_en,
            chroma=chroma,
            is_single_note=False,
        )
