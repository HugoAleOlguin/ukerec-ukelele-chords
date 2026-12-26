import os
import sys
import numpy as np
import colorama
from colorama import Fore, Style, Back
from ukelele_chord.chord_definitions import NOTE_NAMES_ES
from ukelele_chord.chord_classifier import DetectionResult

colorama.init(autoreset=True)

def format_vu_meter(db: float, min_db: float = -60.0, max_db: float = 0.0, width: int = 24) -> str:
    """Genera una barra de vúmetro con colores de verde a rojo según el nivel dBFS."""
    clamped_db = max(min_db, min(max_db, db))
    ratio = (clamped_db - min_db) / (max_db - min_db)
    filled_len = int(round(ratio * width))
    empty_len = width - filled_len
    
    # Colorear según nivel
    if ratio < 0.6:
        bar_color = Fore.GREEN
    elif ratio < 0.85:
        bar_color = Fore.YELLOW
    else:
        bar_color = Fore.RED

    blocks = "█" * filled_len
    spaces = "░" * empty_len
    return f"{bar_color}[{blocks}{Fore.LIGHTBLACK_EX}{spaces}{bar_color}] {Style.RESET_ALL}{db:5.1f} dBFS"

def format_chroma_bar(chroma: np.ndarray) -> str:
    """Genera una vista compacta de las 12 notas de Do a Si con su intensidad."""
    parts = []
    max_c = float(np.max(chroma)) if len(chroma) > 0 else 1.0
    if max_c < 1e-4:
        max_c = 1.0

    for i, note in enumerate(NOTE_NAMES_ES):
        val = chroma[i] / max_c
        if val > 0.6:
            color = Fore.GREEN + Style.BRIGHT
            icon = "■"
        elif val > 0.3:
            color = Fore.YELLOW
            icon = "▪"
        else:
            color = Fore.LIGHTBLACK_EX
            icon = "·"
        parts.append(f"{color}{note}:{icon}{Style.RESET_ALL}")
    return " ".join(parts)

class ConsoleRenderer:
    """Renderizador optimizado para terminal con actualización in-place sin parpadeos."""

    def __init__(self, device_name: str, sample_rate: int, noise_threshold_db: float):
        self.device_name = device_name
        self.sample_rate = sample_rate
        self.noise_threshold_db = noise_threshold_db
        self.initialized = False

    def clear(self):
        """Limpia la terminal una sola vez al arrancar."""
        os.system("cls" if os.name == "nt" else "clear")

    def render(self, result: DetectionResult):
        # Reposicionar el cursor al inicio para evitar parpadeos
        sys.stdout.write("\033[H")
        
        vu = format_vu_meter(result.rms_db)
        chroma_view = format_chroma_bar(result.chroma)

        lines = []
        lines.append(f"{Fore.CYAN}{Style.BRIGHT}========================================================================{Style.RESET_ALL}")
        lines.append(f"{Fore.YELLOW}{Style.BRIGHT}            UKEREC - RECONOCEDOR DE ACORDES EN TIEMPO REAL             {Style.RESET_ALL}")
        lines.append(f"{Fore.CYAN}========================================================================{Style.RESET_ALL}")
        lines.append(f" Micrófono:     {Fore.WHITE}{self.device_name}{Style.RESET_ALL}")
        lines.append(f" Frecuencia:    {Fore.WHITE}{self.sample_rate} Hz | Ukelele (Afinación Estándar G-C-E-A){Style.RESET_ALL}")
        lines.append(f" Umbral Ruido:  {Fore.WHITE}{self.noise_threshold_db:.1f} dBFS{Style.RESET_ALL}")
        lines.append(f"{Fore.CYAN}------------------------------------------------------------------------{Style.RESET_ALL}")
        lines.append(f" Nivel Señal:   {vu}")

        if result.is_silent:
            status_text = f"{Fore.LIGHTBLACK_EX}[ ESPERANDO / SILENCIO ]{Style.RESET_ALL}"
            chord_line_es = f"{Fore.LIGHTBLACK_EX}--- Toca un acorde o puntea una nota ---{Style.RESET_ALL}"
            notes_str = "-"
            conf_str = "0%"
        elif result.is_single_note:
            status_text = f"{Fore.CYAN}{Style.BRIGHT}[ NOTA / PUNTEO DETECTADO ]{Style.RESET_ALL}"
            chord_line_es = f"{Fore.WHITE}{Back.BLUE}{Style.BRIGHT}  >>>  {result.display_name.upper()}  <<<  {Style.RESET_ALL}"
            notes_str = ", ".join(result.detected_notes_es) if result.detected_notes_es else "-"
            conf_percent = int(result.confidence * 100)
            conf_bar = "█" * (conf_percent // 5) + "░" * (20 - (conf_percent // 5))
            conf_str = f"{Fore.CYAN}[{conf_bar}] {conf_percent}%{Style.RESET_ALL}"
        elif result.chord_code:
            status_text = f"{Fore.GREEN}{Style.BRIGHT}[ ACORDE / RASGUEO DETECTADO ]{Style.RESET_ALL}"
            chord_line_es = f"{Fore.WHITE}{Back.GREEN}{Style.BRIGHT}  >>>  {result.name_es.upper()} ({result.chord_code})  <<<  {Style.RESET_ALL}"
            notes_str = ", ".join(result.detected_notes_es) if result.detected_notes_es else "-"
            conf_percent = int(result.confidence * 100)
            conf_bar = "█" * (conf_percent // 5) + "░" * (20 - (conf_percent // 5))
            conf_str = f"{Fore.GREEN}[{conf_bar}] {conf_percent}%{Style.RESET_ALL}"
        else:
            status_text = f"{Fore.YELLOW}[ RECONOCIENDO... ]{Style.RESET_ALL}"
            chord_line_es = f"{Fore.YELLOW}Escuchando cuerdas...{Style.RESET_ALL}"
            notes_str = ", ".join(result.detected_notes_es) if result.detected_notes_es else "-"
            conf_str = f"{int(result.confidence * 100)}%"

        lines.append(f" Estado:        {status_text}")
        lines.append("")
        lines.append(f"  +------------------------------------------------------------------+")
        lines.append(f"  | {chord_line_es.center(64)} |")
        lines.append(f"  +------------------------------------------------------------------+")
        lines.append("")
        lines.append(f" Notas activas: {Fore.CYAN}{notes_str}{Style.RESET_ALL}")
        lines.append(f" Confianza:     {conf_str}")
        lines.append(f" Energía croma: {chroma_view}")
        lines.append(f"{Fore.CYAN}------------------------------------------------------------------------{Style.RESET_ALL}")
        lines.append(f" {Fore.LIGHTBLACK_EX}Presiona Ctrl + C en cualquier momento para salir.{Style.RESET_ALL}")
        lines.append(f"{Fore.CYAN}========================================================================{Style.RESET_ALL}")
        
        # Unir y rellenar con espacios para limpiar restos de texto si alguna línea anterior era más larga
        output_text = "\n".join(lines)
        sys.stdout.write(output_text + "\n")
        sys.stdout.flush()
