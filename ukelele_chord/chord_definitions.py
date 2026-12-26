import numpy as np

# 12 clases de tono cromáticas
NOTE_NAMES_EN = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_ES = ["Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]

# Mapeo rápido de nombre de nota a índice de semitono
NOTE_TO_INDEX = {note: i for i, note in enumerate(NOTE_NAMES_EN)}
INDEX_TO_NOTE_ES = {i: note for i, note in enumerate(NOTE_NAMES_ES)}
INDEX_TO_NOTE_EN = {i: note for i, note in enumerate(NOTE_NAMES_EN)}

# Definición de fórmulas de intervalos para acordes comunes en Ukelele
CHORD_QUALITIES = {
    "": {  # Mayor
        "name_es": "Mayor",
        "intervals": [0, 4, 7],
        "weights": [1.0, 0.85, 0.85],
    },
    "m": {  # Menor
        "name_es": "menor",
        "intervals": [0, 3, 7],
        "weights": [1.0, 0.85, 0.85],
    },
    "7": {  # Séptima dominante
        "name_es": "7ma",
        "intervals": [0, 4, 7, 10],
        "weights": [1.0, 0.8, 0.8, 0.75],
    },
    "maj7": {  # Séptima mayor
        "name_es": "Maj7",
        "intervals": [0, 4, 7, 11],
        "weights": [1.0, 0.8, 0.8, 0.75],
    },
    "m7": {  # Menor séptima
        "name_es": "m7",
        "intervals": [0, 3, 7, 10],
        "weights": [1.0, 0.8, 0.8, 0.75],
    },
}

def _build_chord_templates():
    """Genera las plantillas de vector croma (12 dimensiones) para todos los acordes."""
    templates = {}
    for root_idx, root_en in enumerate(NOTE_NAMES_EN):
        root_es = NOTE_NAMES_ES[root_idx]
        for quality_suffix, quality_info in CHORD_QUALITIES.items():
            chord_code = f"{root_en}{quality_suffix}"
            name_es = f"{root_es} {quality_info['name_es']}"
            display_name = f"{name_es} ({chord_code})"

            # Crear vector de 12 clases de tono
            vector = np.zeros(12, dtype=np.float32)
            notes_indices = []
            for interval, weight in zip(quality_info["intervals"], quality_info["weights"]):
                idx = (root_idx + interval) % 12
                vector[idx] += weight
                if idx not in notes_indices:
                    notes_indices.append(idx)

            # Normalizar vector L2
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector = vector / norm

            templates[chord_code] = {
                "root_en": root_en,
                "root_es": root_es,
                "quality": quality_suffix,
                "name_es": name_es,
                "display_name": display_name,
                "notes_indices": notes_indices,
                "notes_es": [NOTE_NAMES_ES[i] for i in notes_indices],
                "notes_en": [NOTE_NAMES_EN[i] for i in notes_indices],
                "vector": vector,
            }
    return templates

CHORD_TEMPLATES = _build_chord_templates()

def get_chord_display_name(chord_key: str) -> str:
    """Devuelve el nombre con notación en español Do-Re-Mi y código anglosajón."""
    if chord_key in CHORD_TEMPLATES:
        return CHORD_TEMPLATES[chord_key]["display_name"]
    return chord_key

def get_chord_notes_es(chord_key: str) -> list:
    """Devuelve la lista de notas que componen el acorde en español (Do, Re, Mi...)."""
    if chord_key in CHORD_TEMPLATES:
        return CHORD_TEMPLATES[chord_key]["notes_es"]
    return []
