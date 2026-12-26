# UKEREC - Reconocedor de Acordes de Ukelele en Tiempo Real

Reconocedor de acordes de ukelele de latencia ultra-baja (<100 ms) basado en Procesamiento Digital de Señales (DSP) e interpolación parabólica de picos espectrales (Spectral Peak Picking).

Muestra en tiempo real tanto el **cifrado estándar (C, Am, G7)** como la **notación en Solfeo latino (Do Mayor, La menor, Sol 7ma)**.

<p align="center">
  <img src="assets/1.png" width="460" alt="UKEREC en consola" />
</p>

---

## 🚀 Inicio Rápido

### Opción 1: Ejecutar directamente con el script
Haz doble clic en:
```bat
iniciar.bat
```

### Opción 2: Desde la terminal / PowerShell
```powershell
.venv\Scripts\python.exe main.py
```

---

## 🎙️ Configuración y Opciones

### Listar micrófonos disponibles:
```powershell
.venv\Scripts\python.exe main.py --list-devices
```

### Usar un micrófono específico:
```powershell
.venv\Scripts\python.exe main.py --device 1
```

### Ajustar sensibilidad / umbral de confianza:
```powershell
.venv\Scripts\python.exe main.py --confidence 0.60
```

---

## 🎼 Afinación y Acordes Reconocidos
* **Afinación:** Estándar de ukelele soprano / concierto / tenor (**Sol - Do - Mi - La / G-C-E-A**).
* **Familias de Acordes:**
  * Mayores: Do, Re, Mi, Fa, Sol, La, Si (C, D, E, F, G, A, B).
  * Menores: Do m, Re m, Mi m, Fa m, Sol m, La m, Si m (Cm, Dm, Em, Fm, Gm, Am, Bm).
  * Séptimas y Séptimas Mayores (7, Maj7, m7).

---

## 🧪 Pruebas Unitarias
Para correr la suite de verificación automatizada:
```powershell
.venv\Scripts\python.exe -m pytest
```
