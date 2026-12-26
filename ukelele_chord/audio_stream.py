import threading
import numpy as np
import sounddevice as sd
from typing import Optional, Callable, Dict, Any, List


class AudioBuffer:
    """
    Buffer circular para acumulación de muestras de audio y extracción
    de ventanas de tamaño fijo con solapamiento (overlap).
    """

    def __init__(self, target_size: int = 4096):
        self.target_size = target_size
        self._buffer = np.zeros(target_size, dtype=np.float32)
        self._filled = 0
        self._lock = threading.Lock()

    def push(self, samples: np.ndarray):
        """Agrega nuevas muestras al final del buffer circular."""
        samples_flat = samples.flatten().astype(np.float32)
        n = len(samples_flat)
        if n == 0:
            return

        with self._lock:
            if n >= self.target_size:
                self._buffer[:] = samples_flat[-self.target_size :]
                self._filled = self.target_size
            else:
                self._buffer[:-n] = self._buffer[n:]
                self._buffer[-n:] = samples_flat
                self._filled = min(self.target_size, self._filled + n)

    def is_ready(self) -> bool:
        """Indica si el buffer ya tiene al menos `target_size` muestras."""
        with self._lock:
            return self._filled >= self.target_size

    def get_window(self) -> np.ndarray:
        """Retorna una copia de la ventana actual de tamaño fijo."""
        with self._lock:
            return self._buffer.copy()


class AudioStreamManager:
    """
    Maneja la captura de audio por streaming en tiempo real usando sounddevice.
    """

    def __init__(
        self,
        target_sr: int = 44100,
        block_size: int = 2048,
        window_size: int = 4096,
        device_id: Optional[int] = None,
        gain: float = 1.2,
    ):
        self.target_sr = target_sr
        self.block_size = block_size
        self.window_size = window_size
        self.device_id = device_id
        self.gain = gain
        self.stream: Optional[sd.InputStream] = None
        self.buffer = AudioBuffer(target_size=window_size)
        self.actual_sr = target_sr
        self.device_name = "Predeterminado"

    @staticmethod
    def get_input_devices() -> List[Dict[str, Any]]:
        """Lista todos los dispositivos de entrada disponibles."""
        devices = sd.query_devices()
        input_devs = []
        for i, dev in enumerate(devices):
            if dev.get("max_input_channels", 0) > 0:
                hostapi = sd.query_hostapis(dev.get("hostapi", 0))["name"]
                input_devs.append(
                    {
                        "id": i,
                        "name": dev.get("name"),
                        "hostapi": hostapi,
                        "channels": dev.get("max_input_channels"),
                        "default_samplerate": int(dev.get("default_samplerate", 44100)),
                    }
                )
        return input_devs

    def _select_device_and_rate(self):
        """Selecciona el dispositivo y la tasa de muestreo adecuada priorizando WASAPI en Windows."""
        if self.device_id is None:
            # Buscar el dispositivo de entrada por defecto de WASAPI (Windows)
            try:
                for api in sd.query_hostapis():
                    if "WASAPI" in api.get("name", ""):
                        def_in = api.get("default_input_device", -1)
                        if def_in is not None and def_in >= 0:
                            self.device_id = def_in
                            break
            except Exception:
                pass

            # Si no encontró WASAPI, usar el predeterminado general
            if self.device_id is None:
                try:
                    default_in = sd.default.device[0]
                    if default_in is not None and default_in >= 0:
                        self.device_id = default_in
                except Exception:
                    self.device_id = None

        if self.device_id is not None:
            info = sd.query_devices(self.device_id)
            hostapi_name = sd.query_hostapis(info.get("hostapi", 0))["name"]
            self.device_name = f"{info['name']} ({hostapi_name} - ID: {self.device_id})"
            dev_sr = int(info.get("default_samplerate", 44100))
            self.actual_sr = dev_sr if dev_sr in (44100, 48000) else 44100
        else:
            self.device_name = "Micrófono Predeterminado del Sistema"
            self.actual_sr = self.target_sr

    def _audio_callback(self, indata, frames, time_info, status):
        """Callback invocado por el hilo de audio de alta prioridad de PortAudio."""
        # Convertir a mono y aplicar ganancia preamplificada
        mono_audio = np.clip(indata[:, 0] * self.gain, -1.0, 1.0)
        self.buffer.push(mono_audio)

    def start(self, exclusive: bool = True):
        """Inicia el stream de captura de audio con soporte para WASAPI Exclusive."""
        self._select_device_and_rate()
        
        # Validar si el sample rate es compatible con el dispositivo
        try:
            sd.check_input_settings(
                device=self.device_id,
                channels=1,
                samplerate=self.actual_sr,
            )
        except Exception:
            # Fallback a 48000 o 44100
            fallback_sr = 48000 if self.actual_sr == 44100 else 44100
            try:
                sd.check_input_settings(device=self.device_id, channels=1, samplerate=fallback_sr)
                self.actual_sr = fallback_sr
            except Exception:
                pass

        extra_settings = None
        if exclusive and self.device_id is not None:
            try:
                info = sd.query_devices(self.device_id)
                hostapi = sd.query_hostapis(info.get("hostapi", 0))["name"]
                if "WASAPI" in hostapi:
                    extra_settings = sd.WasapiSettings(exclusive=True)
            except Exception:
                extra_settings = None

        try:
            self.stream = sd.InputStream(
                device=self.device_id,
                channels=1,
                samplerate=self.actual_sr,
                blocksize=self.block_size,
                dtype="float32",
                extra_settings=extra_settings,
                callback=self._audio_callback,
            )
            self.stream.start()
        except Exception as e:
            if extra_settings is not None:
                # Fallback en modo compartido si exclusive está bloqueado
                self.stream = sd.InputStream(
                    device=self.device_id,
                    channels=1,
                    samplerate=self.actual_sr,
                    blocksize=self.block_size,
                    dtype="float32",
                    callback=self._audio_callback,
                )
                self.stream.start()
            else:
                raise e

    def stop(self):
        """Detiene y cierra el stream de captura."""
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def get_latest_window(self) -> np.ndarray:
        """Obtiene la ventana de audio más reciente para procesamiento DSP."""
        return self.buffer.get_window()

    def is_ready(self) -> bool:
        """Indica si ya se acumularon suficientes muestras para analizar."""
        return self.buffer.is_ready()
