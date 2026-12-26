import sys
import time
import argparse
import numpy as np
import colorama
from colorama import Fore, Style

from ukelele_chord.audio_stream import AudioStreamManager
from ukelele_chord.chord_classifier import ChordClassifier
from ukelele_chord.console_ui import ConsoleRenderer

colorama.init(autoreset=True)

# Asegurar compatibilidad total de codificación UTF-8 en Windows Terminal y PowerShell
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="UKEREC - Reconocedor de Acordes de Ukelele en Tiempo Real"
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="Listar todos los micrófonos disponibles y salir",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="ID del dispositivo de audio de entrada a utilizar",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=1.2,
        help="Ganancia de software del micrófono (por defecto 1.2x)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.65,
        help="Umbral mínimo de confianza armónica (0.0 a 1.0, por defecto 0.65)",
    )
    parser.add_argument(
        "--shared",
        action="store_true",
        help="Usar modo WASAPI compartido en lugar del modo exclusivo (sin filtros)",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Ejecutar calibración de ruido de 1 segundo al inicio",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.008,
        help="Umbral de ruido RMS base (por defecto 0.008)",
    )
    return parser.parse_args()


def list_devices():
    devices = AudioStreamManager.get_input_devices()
    print(f"\n{Fore.CYAN}{Style.BRIGHT}=== DISPOSITIVOS DE ENTRADA DISPONIBLES ==={Style.RESET_ALL}\n")
    if not devices:
        print(f"{Fore.RED}No se detectaron micrófonos disponibles.{Style.RESET_ALL}")
        return

    for dev in devices:
        print(
            f"  {Fore.YELLOW}[ID {dev['id']:2d}]{Style.RESET_ALL} {dev['name']} "
            f"({dev['hostapi']}, Canales: {dev['channels']}, Fs: {dev['default_samplerate']} Hz)"
        )
    print(
        f"\n{Fore.GREEN}Uso: python main.py --device <ID>{Style.RESET_ALL} para seleccionar un micrófono específico.\n"
    )


def calibrate_noise(stream_mgr: AudioStreamManager, duration: float = 1.0) -> tuple[float, float]:
    """Mide el piso de ruido ambiente durante un breve lapso si se solicita explícitamente."""
    print(f"\n{Fore.YELLOW}Calibrando micrófono y nivel de ruido ambiente...{Style.RESET_ALL}")
    print(f"{Fore.LIGHTBLACK_EX}Por favor, no toques el ukelele durante {duration:.1f} segundo.{Style.RESET_ALL}")

    start_time = time.time()
    rms_values = []

    while time.time() - start_time < duration:
        if stream_mgr.is_ready():
            window = stream_mgr.get_latest_window()
            rms = float(np.sqrt(np.mean(window ** 2)))
            rms_values.append(rms)
        time.sleep(0.04)

    if rms_values:
        max_noise = float(np.max(rms_values))
        # Umbral con tope máximo para no enmudecer el ukelele
        threshold_rms = min(max(max_noise * 1.35 + 0.001, 0.002), 0.006)
    else:
        threshold_rms = 0.0025

    threshold_db = 20.0 * np.log10(max(threshold_rms, 1e-6))
    print(f"{Fore.GREEN}✓ Calibración completada! Piso de ruido: {threshold_db:.1f} dBFS.{Style.RESET_ALL}\n")
    time.sleep(0.4)
    return threshold_rms, threshold_db


def main():
    args = parse_args()

    if args.list_devices:
        list_devices()
        return 0

    print(f"{Fore.CYAN}Iniciando motor de audio...{Style.RESET_ALL}")
    stream_mgr = AudioStreamManager(
        target_sr=44100,
        block_size=2048,
        window_size=4096,
        device_id=args.device,
        gain=args.gain,
    )

    use_exclusive = not args.shared

    try:
        stream_mgr.start(exclusive=use_exclusive)
    except Exception as e:
        print(f"\n{Fore.RED}Error al iniciar el micrófono:{Style.RESET_ALL} {e}")
        print(f"{Fore.YELLOW}Ejecuta 'python main.py --list-devices' para ver los dispositivos válidos.{Style.RESET_ALL}")
        return 1

    try:
        if args.calibrate:
            noise_rms, noise_db = calibrate_noise(stream_mgr)
        else:
            noise_rms = args.threshold
            noise_db = 20.0 * np.log10(max(noise_rms, 1e-6))

        classifier = ChordClassifier(
            sample_rate=stream_mgr.actual_sr,
            n_fft=stream_mgr.window_size,
            noise_threshold_rms=noise_rms,
            min_confidence=args.confidence,
        )

        renderer = ConsoleRenderer(
            device_name=stream_mgr.device_name,
            sample_rate=stream_mgr.actual_sr,
            noise_threshold_db=noise_db,
        )
        renderer.clear()

        # Bucle reactivo en tiempo real (~25 actualizaciones por segundo)
        while True:
            if stream_mgr.is_ready():
                window = stream_mgr.get_latest_window()
                result = classifier.classify(window)
                renderer.render(result)
            time.sleep(0.04)

    except KeyboardInterrupt:
        pass
    finally:
        stream_mgr.stop()
        print(f"\n\n{Fore.CYAN}Sesión finalizada. ¡Hasta la próxima!{Style.RESET_ALL}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
