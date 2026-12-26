import sys
import time
import numpy as np
import colorama
from colorama import Fore, Style
import sounddevice as sd

from ukelele_chord.audio_stream import AudioStreamManager
from ukelele_chord.chord_definitions import NOTE_NAMES_ES, NOTE_NAMES_EN

colorama.init(autoreset=True)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def get_pitch_info(freq: float) -> str:
    if freq < 80.0 or freq > 4000.0:
        return "-"
    midi = 69.0 + 12.0 * np.log2(freq / 440.0)
    nearest_midi = int(round(midi))
    cents = int((midi - nearest_midi) * 100)
    pc = nearest_midi % 12
    octave = (nearest_midi // 12) - 1
    sign = "+" if cents >= 0 else ""
    return f"{NOTE_NAMES_ES[pc]}{octave} ({NOTE_NAMES_EN[pc]}{octave}) {sign}{cents}c"


def run_diagnostico():
    print(f"\n{Fore.CYAN}{Style.BRIGHT}========================================================================{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}{Style.BRIGHT}           HERRAMIENTA DE DIAGNÓSTICO EN VIVO DE MICRÓFONO               {Style.RESET_ALL}")
    print(f"{Fore.CYAN}========================================================================{Style.RESET_ALL}\n")

    stream_mgr = AudioStreamManager(target_sr=44100, block_size=2048, window_size=4096, gain=1.2)

    try:
        stream_mgr.start(exclusive=True)
    except Exception as e:
        print(f"{Fore.RED}Error al iniciar micrófono:{Style.RESET_ALL} {e}")
        return

    print(f"  Dispositivo conectado:  {Fore.GREEN}{stream_mgr.device_name}{Style.RESET_ALL}")
    print(f"  Tasa de muestreo:       {Fore.WHITE}{stream_mgr.actual_sr} Hz{Style.RESET_ALL}")
    print(f"  Ganancia de pre-amplif: {Fore.WHITE}{stream_mgr.gain:.1f}x{Style.RESET_ALL}")
    print(f"\n{Fore.YELLOW}Toca una cuerda suelta o haz un rasgueo ahora frente a la pantalla...{Style.RESET_ALL}")
    print(f"{Fore.LIGHTBLACK_EX}Presiona Ctrl+C para salir del diagnóstico.{Style.RESET_ALL}\n")

    time.sleep(1.0)

    try:
        while True:
            if stream_mgr.is_ready():
                block = stream_mgr.get_latest_window()
                rms = float(np.sqrt(np.mean(block ** 2)))
                db = 20.0 * np.log10(max(rms, 1e-6))
                peak = float(np.max(np.abs(block)))
                peak_db = 20.0 * np.log10(max(peak, 1e-6))

                # FFT para encontrar la frecuencia dominante
                windowed = block * np.hanning(len(block))
                spec = np.abs(np.fft.rfft(windowed))
                freqs = np.fft.rfftfreq(len(block), 1.0 / stream_mgr.actual_sr)

                # Buscar pico en rango de ukelele (150 Hz - 3000 Hz)
                valid_mask = (freqs >= 150.0) & (freqs <= 3000.0)
                if np.any(valid_mask) and peak > 0.005:
                    sub_spec = spec[valid_mask]
                    sub_freqs = freqs[valid_mask]
                    top_idx = np.argmax(sub_spec)
                    dom_freq = float(sub_freqs[top_idx])
                    pitch_info = get_pitch_info(dom_freq)
                    freq_str = f"{dom_freq:6.1f} Hz -> {Fore.GREEN}{pitch_info}{Style.RESET_ALL}"
                else:
                    freq_str = f"{Fore.LIGHTBLACK_EX}Silencio / Sin tono claro{Style.RESET_ALL}"

                # Vúmetro
                clamped_db = max(-60.0, min(0.0, db))
                ratio = (clamped_db - -60.0) / 60.0
                bar_len = int(ratio * 25)
                bar = "█" * bar_len + "░" * (25 - bar_len)

                status_color = Fore.GREEN if peak > 0.015 else (Fore.YELLOW if peak > 0.005 else Fore.LIGHTBLACK_EX)
                sys.stdout.write(
                    f"\r{status_color}[{bar}] RMS: {db:5.1f} dBFS | Pico: {peak_db:5.1f} dBFS | {freq_str}     "
                )
                sys.stdout.flush()

            time.sleep(0.04)

    except KeyboardInterrupt:
        pass
    finally:
        stream_mgr.stop()
        print("\n\nDiagnóstico finalizado.\n")


if __name__ == "__main__":
    run_diagnostico()
