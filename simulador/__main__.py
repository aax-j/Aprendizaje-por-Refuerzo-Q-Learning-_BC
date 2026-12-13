# Lanzador unificado del paquete `simulador`:
# - `python -m simulador [args...]`       -> inicia Streamlit con `simulador/app.py`
# - `python -m simulador test [args...]`  -> ejecuta la suite de pruebas (`pytest -v`)

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List

RAIZ_REPO = Path(__file__).resolve().parent.parent
RUTA_APP = Path(__file__).resolve().parent / "app.py"

ALIAS_TEST = {"test", "tests", "pytest", "pruebas", "--test"}
ALIAS_AYUDA = {"-h", "--help", "help", "ayuda"}


def _imprimir_ayuda() -> None:
    mensaje = (
        "Lanzador del Simulador Interactivo · Grupo 3 (Q-Learning)\n\n"
        "Uso:\n"
        "  python -m simulador [opciones_streamlit...]   Inicia el simulador web en Streamlit.\n"
        "  python -m simulador test [opciones_pytest...] Ejecuta las pruebas de verificación (pytest -v).\n"
        "  python -m simulador --help                    Muestra esta ayuda.\n\n"
        "Comandos equivalentes sin activar .venv en Windows:\n"
        "  .\\.venv\\Scripts\\python -m simulador\n"
        "  .\\.venv\\Scripts\\python -m simulador test\n"
    )
    print(mensaje)


def main(argv: List[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if args and args[0].lower() in ALIAS_AYUDA:
        _imprimir_ayuda()
        return 0

    if args and args[0].lower() in ALIAS_TEST:
        pytest_args = args[1:]
        flags_verbosidad = {"-v", "-vv", "-vvv", "-q", "--quiet"}
        if not any(flag in pytest_args for flag in flags_verbosidad):
            pytest_args = ["-v", *pytest_args]
        cmd = [sys.executable, "-m", "pytest", *pytest_args]
        return subprocess.call(cmd, cwd=str(RAIZ_REPO))

    cmd = [sys.executable, "-m", "streamlit", "run", str(RUTA_APP), *args]
    try:
        return subprocess.call(cmd, cwd=str(RAIZ_REPO))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
