"""O ano de contribuições como uma onda.

    assets/atividade.svg          versão larga
    assets/atividade-celular.svg  a mesma onda, para telas estreitas

A altura é o total de contribuições por semana, suavizado pela equação do calor.

Uso:   GITHUB_TOKEN=... python3 scripts/estatisticas.py
Teste: python3 scripts/estatisticas.py --dados resposta.json

Roda todo dia no GitHub Actions (.github/workflows/atualizar.yml). Com o token do
Actions, a API só devolve o que é público. Se a consulta falhar, o programa termina
com erro antes de tocar nos SVGs que já existem.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date

import numpy as np

import tema as T

USUARIO = "emanuelpintosampaio"
MESES = "jan fev mar abr mai jun jul ago set out nov dez".split()


CONSULTA = """
query($login: String!) {
  user(login: $login) {
    contributionsCollection {
      contributionCalendar {
        totalContributions
        weeks { contributionDays { date contributionCount } }
      }
    }
  }
}"""


# Dados -----------------------------------------------------------------------

def busca(token: str) -> dict:
    """O calendário do último ano, com três tentativas para falhas passageiras."""
    corpo = json.dumps({"query": CONSULTA,
                        "variables": {"login": USUARIO}}).encode()
    pedido = urllib.request.Request(
        "https://api.github.com/graphql", data=corpo,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                 "User-Agent": "estatisticas-do-perfil"})
    for tentativa in range(3):
        try:
            with urllib.request.urlopen(pedido, timeout=30) as r:
                resposta = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code < 500 or tentativa == 2:
                raise RuntimeError(f"a API do GitHub respondeu {e.code}") from None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            if tentativa == 2:
                raise RuntimeError(f"sem resposta da API do GitHub: {e}") from None
        time.sleep(4 * (tentativa + 1))
    if resposta.get("errors"):
        raise RuntimeError("; ".join(e.get("message", "?") for e in resposta["errors"]))
    return resposta


def organiza(resposta: dict) -> tuple[np.ndarray, list[date]]:
    """Devolve (contribuições de cada semana, domingo de cada semana)."""
    semanas = resposta["data"]["user"]["contributionsCollection"]["contributionCalendar"]["weeks"]
    if not semanas:
        raise RuntimeError("a API devolveu um calendário vazio")
    totais, domingos = [], []
    for s in semanas:
        dias = s["contributionDays"]
        primeiro = date.fromisoformat(dias[0]["date"])
        domingos.append(date.fromordinal(primeiro.toordinal() - primeiro.isoweekday() % 7))
        totais.append(sum(d["contributionCount"] for d in dias))
    return np.array(totais, float), domingos


# Utilidades de desenho -------------------------------------------------------

def num(v: float, casas: int = 2) -> str:
    s = f"{v:.{casas}f}"
    s = s.rstrip("0").rstrip(".") if "." in s else s
    return "0" if s in ("-0", "") else s


def inteiro(v: float) -> str:
    return f"{int(v):,}".replace(",", ".")


def marcos(domingos: list[date]) -> list[tuple[int, str]]:
    """(coluna, mês) na primeira semana cujo domingo já cai no mês, como no GitHub."""
    m = [(j, MESES[d.month - 1]) for j, d in enumerate(domingos)
         if d.day <= 7 and len(domingos) - j >= 2]
    if not m or m[0][0] >= 3:
        m.insert(0, (0, MESES[domingos[0].month - 1]))
    return m


# A onda -----------------------------------------------------------------------

ESPALHA = .95                                    # √(2Dt), em semanas
PONTOS = 240
TITULO = "Contribuições no GitHub ao longo do último ano"


def suaviza(totais: np.ndarray) -> np.ndarray:
    """Solução de u_t = D u_xx com fluxo nulo nas pontas, em PONTOS posições do ano."""
    n = len(totais)
    x = np.linspace(0, n, PONTOS)[:, None]
    c = np.arange(n) + .5                        # cada semana é uma fonte no seu centro
    fontes = np.concatenate([c, -c, 2 * n - c])  # e os reflexos dela nas duas pontas
    nucleo = np.exp(-((x - fontes) / ESPALHA) ** 2 / 2) / (ESPALHA * np.sqrt(2 * np.pi))
    return nucleo @ np.tile(totais, 3)


def atividade(totais: np.ndarray, domingos: list[date], celular: bool = False) -> str:
    W, H, margem, alto = (T.MEIA, 268, 22, 132) if celular else (T.LARGURA, 256, 32, 128)
    grande, medio, letra = (50, 20, 20) if celular else (38, 18, 15)
    base, p = H - 50, (W - 2 * margem) / len(domingos)
    u = suaviza(totais)
    y = base - alto * u / max(u.max(), 5)
    curva = "M" + "L".join(f"{num(a, 1)} {num(b, 1)}"
                           for a, b in zip(np.linspace(margem, W - margem, PONTOS), y))
    s = (f'<path d="{curva}V{base}H{margem}Z" fill="url(#agua)"/>'
         f'<path id="onda" d="{curva}" fill="none" stroke="{T.CIANO}" stroke-width="2.2" stroke-linejoin="round"/>'
         f'<circle class="ponto" r="5" fill="{T.ESPUMA}"><animateMotion dur="16s" repeatCount="indefinite">'
         '<mpath href="#onda"/></animateMotion></circle>')
    total = int(totais.sum())
    n = inteiro(total)
    s += T.texto(n, margem, 56 if celular else 49, grande, T.GELO, "titulo")
    s += T.texto("contribuição no último ano" if total == 1 else "contribuições no último ano",
                 margem + T.largura(n, grande, "titulo") + 10, 56 if celular else 49, medio, T.SUAVE)
    for j, mes in marcos(domingos)[::2 if celular else 1]:
        s += T.texto(mes, margem + j * p, H - 20, letra, T.SUAVE)
    defs = (f'<linearGradient id="agua" gradientUnits="userSpaceOnUse" x1="0" y1="{base - alto}" x2="0" y2="{base}">'
            f'<stop offset="0" stop-color="{T.AZUL}"/><stop offset="1" stop-color="{T.AZUL}" stop-opacity=".08"/>'
            '</linearGradient>')
    return T.svg(W, H, s, TITULO, f"Onda com {n} contribuições no último ano: quanto mais alta, mais "
                 "contribuições na semana.", "@media (prefers-reduced-motion:reduce){.ponto{display:none}}", defs)


def principal() -> None:
    ap = argparse.ArgumentParser(description="Atualiza os gráficos do perfil.")
    ap.add_argument("--dados", help="lê a resposta da API de um arquivo JSON, sem rede")
    op = ap.parse_args()
    if op.dados:
        with open(op.dados, encoding="utf-8") as arq:
            resposta = json.load(arq)
    else:
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            raise RuntimeError("defina GITHUB_TOKEN")
        resposta = busca(token)
    totais, domingos = organiza(resposta)
    prontos = {
        "atividade.svg": atividade(totais, domingos),
        "atividade-celular.svg": atividade(totais, domingos, celular=True),
    }
    for nome, conteudo in prontos.items():           # só grava depois que tudo deu certo
        T.salvar(nome, conteudo)


if __name__ == "__main__":
    try:
        principal()
    except (RuntimeError, OSError, KeyError, TypeError, ValueError) as erro:
        sys.exit(f"erro: {erro}. Nada foi gravado.")
