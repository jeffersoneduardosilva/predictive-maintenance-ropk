"""
Roda a validacao nas cinco bases (ou so nas indicadas) e grava ../resultados.

Uso:
    python validacao/rodar_todas.py
    python validacao/rodar_todas.py cwru mendeley
"""

import os
import subprocess
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
BASES = ["cwru", "ottawa", "mafaulda", "mendeley", "paderborn"]

if __name__ == "__main__":
    pedidas = sys.argv[1:] or BASES
    if set(pedidas) - set(BASES):
        raise SystemExit(f"Bases validas: {', '.join(BASES)}")
    falharam = []
    for base in pedidas:
        for estagio in ("deteccao", "diagnostico"):
            print("\n" + "=" * 78, flush=True)
            if subprocess.run([sys.executable, os.path.join(AQUI, f"{base}_{estagio}.py")]).returncode:
                falharam.append(f"{base}_{estagio}")
    if falharam:
        raise SystemExit("Nao terminaram: " + ", ".join(falharam))
