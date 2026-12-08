"""Convertit les modèles .gpmodel de la bibliothèque en .onnx.zst (un par sortie).

Usage : .venv/bin/python tools/convert_library.py [dossier de la bibliothèque]
Les originaux sont déplacés dans models/legacy/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from library import Library  # noqa: E402
from onnx_io import convert_library  # noqa: E402

if __name__ == '__main__':
    library = Library(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f'Bibliothèque : {library.root}')
    result = convert_library(library)
    print(f'{len(result)} modèle(s) converti(s).')
