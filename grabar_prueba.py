import sys
import time
import numpy as np
import sounddevice as sd
from scipy.io import wavfile
import colorama
from colorama import Fore, Style

from ukelele_chord.audio_stream import AudioStreamManager
from ukelele_chord.chord_classifier import ChordClassifier
from ukelele_chord.chord_definitions import NOTE_NAMES_ES, NOTE_NAMES_EN

colorama.init(autoreset=True)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def test_recording(duration: int = 5, use_exclusive: bool = True):
    print(f"\n{Fore.CYAN}{Style.BRIGHT}========================================================================{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}{Style.BRIGHT}           PRUEBA DE GRABACIÓN ACÚSTICA DIRECTA (5 SEGUNDOS)             {Style.RESET_ALL}")
    print(f"{Fore.CYAN}========================================================================{Style.RESET_ALL}\n")

    # Intentar WASAPI primero
    stream_mgr = AudioStreamManager(target_sr=48000, block_size=2048, window_size=4096, gain=1.0)
    stream_mgr._select_device_and_rate()

    device_id = stream_mgr.device_id
    sr = stream_mgr.actual_sr
    print(f"  Dispositivo:  {Fore.GREEN}{stream_mgr.device_name}{Style.RESET_ALL}")
    print(f"  Modo:         {Fore.CYAN}{'WASAPI EXCLUSIVO (Sin filtros de Windows)' if use_exclusive else 'WASAPI Compartido'}{Style.RESET_ALL}")
    print(f"  Frecuencia:   {sr} Hz\n")

    extra_settings = None
    if use_exclusive:
        try:
            extra_settings = sd.WasapiSettings(exclusive=True)
        except Exception:
            extra_settings = None

    print(f"{Fore.YELLOW}PREPÁRATE: La grabación comenzará en 1 segundo...{Style.RESET_ALL}")
    time.sleep(1.0)

    print(f"\n{Fore.GREEN}{Style.BRIGHT}>>> ¡¡TOCA TU UKELELE AHORA!! (Rasguea Do Mayor o puntea cuerdas) <<< {Style.RESET_ALL}")
    
    # Barra de progreso de 5 segundos
    frames_total = int(duration * sr)
    try:
        rec = sd.rec(
            frames_total,
            samplerate=sr,
            channels=1,
            device=device_id,
            dtype="float32",
            extra_settings=extra_settings,
        )
        
        for sec in range(duration, 0, -1):
            sys.stdout.write(f"\r  Grabando... {Fore.YELLOW}{sec} segundos restantes{Style.RESET_ALL}   ")
            sys.stdout.flush()
            time.sleep(1.0)
            
        sd.wait()
    except Exception as e:
        if use_exclusive:
            print(f"\n{Fore.YELLOW}Modo exclusivo no disponible ({e}), probando modo estándar...{Style.RESET_ALL}")
            return test_recording(duration=duration, use_exclusive=False)
        else:
            print(f"\n{Fore.RED}Error al grabar:{Style.RESET_ALL} {e}")
            return

    print(f"\n\n{Fore.GREEN}✓ ¡Grabación completada! Analizando audio capturado...{Style.RESET_ALL}\n")

    audio_data = rec[:, 0]
    peak = float(np.max(np.abs(audio_data)))
    rms = float(np.sqrt(np.mean(audio_data ** 2)))
    peak_db = 20.0 * np.log10(max(peak, 1e-6))
    rms_db = 20.0 * np.log10(max(rms, 1e-6))

    # Guardar archivo WAV para que el usuario pueda escucharlo
    filename = "grabacion_test.wav"
    scaled = np.int16(audio_data / max(peak, 1e-4) * 32767 * 0.95) if peak > 0.001 else np.int16(audio_data * 32767)
    wavfile.write(filename, sr, scaled)

    print(f"  {Fore.CYAN}Archivo guardado:{Style.RESET_ALL} {filename} (¡puedes abrirlo y escucharlo!)")
    print(f"  {Fore.CYAN}Nivel Pico:{Style.RESET_ALL}       {peak:7.4f} ({peak_db:5.1f} dBFS)")
    print(f"  {Fore.CYAN}Nivel RMS:{Style.RESET_ALL}        {rms:7.4f} ({rms_db:5.1f} dBFS)")

    if peak < 0.003:
        print(f"\n{Fore.RED}{Style.BRIGHT}❌ EL MICRÓFONO NO REGISTRÓ CASI NADA DE SONIDO ({peak_db:.1f} dBFS).{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}Causas posibles:{Style.RESET_ALL}")
        print("  1. El volumen del micrófono en Windows está muy bajo (al 10% o 20%).")
        print("  2. Windows / Realtek tiene activa la 'Cancelación de Ruido AI' o 'Enfoque de Voz' que silencia el ukelele.")
        print("  3. El micrófono físico seleccionado no es el que estás usando.")
    else:
        print(f"\n{Fore.GREEN}{Style.BRIGHT}✓ Se capturó señal de audio.{Style.RESET_ALL} Analizando acordes...")

        classifier = ChordClassifier(
            sample_rate=sr,
            n_fft=4096,
            noise_threshold_rms=0.002,
            min_confidence=0.45,
            sustain_hold_frames=1,
        )

        # Analizar por bloques de 4096 con salto de 2048
        hop = 2048
        chords_found = []
        for i in range(0, len(audio_data) - 4096, hop):
            block = audio_data[i : i + 4096]
            res = classifier.classify(block)
            if not res.is_silent and res.chord_code:
                time_sec = i / sr
                chords_found.append((time_sec, res.display_name, res.confidence))

        if chords_found:
            print(f"\n{Fore.GREEN}{Style.BRIGHT}¡Acordes / Notas detectados con éxito en la grabación!:{Style.RESET_ALL}")
            # Filtrar repeticiones consecutivas
            last_name = None
            for t_sec, name, conf in chords_found:
                if name != last_name:
                    print(f"   [{t_sec:4.1f}s]  {Fore.YELLOW}{name}{Style.RESET_ALL}  (Confianza: {int(conf*100)}%)")
                    last_name = name
        else:
            print(f"\n{Fore.YELLOW}No se identificaron acordes claros.{Style.RESET_ALL}")
            print("Escucha el archivo 'grabacion_test.wav' para verificar si el ukelele se oye nítido o con distorsión/eco.")


if __name__ == "__main__":
    test_recording(duration=5, use_exclusive=True)
