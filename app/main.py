import os
import sys

from app.logger import configure_logging


def main() -> None:
    configure_logging()

    # Ensure package root is on sys.path so `app` is importable
    # when running this file as a script (python app/main.py).
    root = os.path.dirname(os.path.dirname(__file__))
    if root not in sys.path:
        sys.path.insert(0, root)

    try:
        from app.cli import app
    except Exception as exc:  # pragma: no cover - user environment may lack optional deps
        msg = (
            "No se pudo cargar la interfaz CLI (dependencias faltantes).\n"
            f"Error: {exc}\n\n"
            "Soluciones: instalar dependencias con `pip install -r requirements.txt`,\n"
            "o ejecutar `python -m app.main <comando>` en un entorno con las dependencias.\n"
        )
        # Print friendly message and exit instead of showing full traceback
        sys.stderr.write(msg)
        sys.exit(1)

    # If no subcommand was provided, default to running the benchmark
    # so `python app/main.py > salida.txt` produces useful output instead
    # of the Typer "Missing command" error.
    if len(sys.argv) == 1:
        sys.argv.append("benchmark")

    app()


if __name__ == "__main__":
    main()