import pytest
from ukelele_chord.chord_definitions import (
    NOTE_NAMES_EN,
    NOTE_NAMES_ES,
    CHORD_TEMPLATES,
    get_chord_display_name,
    get_chord_notes_es,
)

def test_note_names_mapping():
    assert len(NOTE_NAMES_EN) == 12
    assert len(NOTE_NAMES_ES) == 12
    assert NOTE_NAMES_EN[0] == "C"
    assert NOTE_NAMES_ES[0] == "Do"
    assert NOTE_NAMES_EN[9] == "A"
    assert NOTE_NAMES_ES[9] == "La"

def test_chord_templates_coverage():
    # Debería contener al menos los 12 mayores y 12 menores
    assert "C" in CHORD_TEMPLATES
    assert "Am" in CHORD_TEMPLATES
    assert "G" in CHORD_TEMPLATES
    assert "F" in CHORD_TEMPLATES
    assert "G7" in CHORD_TEMPLATES

    # Verificar que el acorde de C (Do Mayor) tiene activas las notas C(0), E(4), G(7)
    c_template = CHORD_TEMPLATES["C"]["vector"]
    assert c_template[0] > 0  # C
    assert c_template[4] > 0  # E
    assert c_template[7] > 0  # G
    assert c_template[1] == 0 # C#

def test_chord_display_name_in_spanish():
    # Verificación de Solfeo Latino requerido por el usuario (Do, Re, Mi...)
    assert get_chord_display_name("C") == "Do Mayor (C)"
    assert get_chord_display_name("Am") == "La menor (Am)"
    assert get_chord_display_name("G7") == "Sol 7ma (G7)"
    assert get_chord_display_name("F#m") == "Fa# menor (F#m)" or get_chord_display_name("F#m") == "Fa sostenido menor (F#m)"

def test_chord_notes_in_spanish():
    notes_c = get_chord_notes_es("C")
    assert "Do" in notes_c
    assert "Mi" in notes_c
    assert "Sol" in notes_c

    notes_am = get_chord_notes_es("Am")
    assert "La" in notes_am
    assert "Do" in notes_am
    assert "Mi" in notes_am
