"""Roda os experimentos E2 e E5 do TCC e guarda as curvas usadas no card do TCC.

E2 é o sistema completo e E5 o modelo simplificado, ambos com Euler explícito e
passo adaptativo PID, para gotas de 30 e 500 µm. Precisa do repositório do TCC:

    git clone https://github.com/emanuelpintosampaio/TCC
    python3 scripts/extrai_tcc.py TCC/codigos
"""
import json
import os
import runpy
import sys
from pathlib import Path

import matplotlib
import numpy as np

SAIDA = Path(__file__).resolve().parent / "dados" / "tcc_curvas.json"
EXPERIMENTOS = ("E2_30", "E5_30", "E2_500", "E5_500")


def primeira(variaveis: dict, *nomes: str) -> np.ndarray:
    """O primeiro vetor existente entre os nomes (cada script do TCC usa um)."""
    return next(np.asarray(variaveis[n], float) for n in nomes if n in variaveis)


def main(codigos: str) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.savefig = lambda *a, **k: None      # só interessam os números

    os.chdir(codigos)
    sys.path.insert(0, ".")
    curvas = {}
    for nome in EXPERIMENTOS:
        v = runpy.run_path(f"{nome}.py")
        t = np.asarray(v["tempo"], float)
        grade = np.concatenate([[0], np.geomspace(1e-3, t[-1], 320)])
        series = {
            "m": primeira(v, "massa_euler"),
            "r": primeira(v, "raio_euler", "raio_simp"),
            "T": primeira(v, "temperatura_euler", "temp_simp"),
        }
        curvas[nome] = {"t": grade.tolist()} | {
            k: np.interp(grade, t, y).tolist() for k, y in series.items()}

    for raio in (30, 500):
        completo, simples = (curvas[f"{e}_{raio}"]["m"][-1] for e in ("E2", "E5"))
        print(f"{raio} µm: erro final do modelo simplificado = {abs(simples / completo - 1):.2%}")
    SAIDA.write_text(json.dumps(curvas))


if __name__ == "__main__":
    main(sys.argv[1])
