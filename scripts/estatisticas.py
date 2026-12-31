"""A atividade no GitHub, em dois desenhos.

    assets/titulos/atividade*.svg  título da seção; o fio ao lado é o ano como uma onda
    assets/difusao.svg             o calendário como condição inicial da equação do calor
    assets/difusao-celular.svg     o mesmo calendário em duas fileiras

Uso:   GITHUB_TOKEN=... python3 scripts/estatisticas.py
Teste: python3 scripts/estatisticas.py --dados resposta.json

Roda todo dia no GitHub Actions (.github/workflows/atualizar.yml). Com o token do
Actions, a API só devolve o que é público. Se a consulta falhar, o programa termina
com erro antes de tocar nos SVGs que já existem.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from datetime import date

import numpy as np

import tema as T
from projetos import titulo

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
    """Devolve (contagem[dia da semana, semana], domingo de cada semana)."""
    usuario = resposta["data"]["user"]
    semanas = usuario["contributionsCollection"]["contributionCalendar"]["weeks"]
    if not semanas:
        raise RuntimeError("a API devolveu um calendário vazio")
    grade = np.zeros((7, len(semanas)))
    domingos = []
    for j, s in enumerate(semanas):
        dias = [(date.fromisoformat(d["date"]), d["contributionCount"])
                for d in s["contributionDays"]]
        primeiro = dias[0][0]
        linha = primeiro.isoweekday() % 7          # domingo = 0
        domingos.append(date.fromordinal(primeiro.toordinal() - linha))
        for d, n in dias:
            grade[d.isoweekday() % 7, j] = n
    return grade, domingos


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


# Onda do título ----------------------------------------------------------------

def suaviza(totais: np.ndarray, pontos: int = 240, espalha: float = .95) -> np.ndarray:
    """Contribuições por semana ao longo do ano, suavizadas pela equação do calor.

    Solução de u_t = D u_xx com fluxo nulo nas pontas; espalha é √(2Dt), em semanas.
    """
    n = len(totais)
    x = np.linspace(0, n, pontos)[:, None]
    c = np.arange(n) + .5                        # cada semana é uma fonte no seu centro
    fontes = np.concatenate([c, -c, 2 * n - c])  # e os reflexos dela nas duas pontas
    nucleo = np.exp(-((x - fontes) / espalha) ** 2 / 2) / (espalha * np.sqrt(2 * np.pi))
    return nucleo @ np.tile(totais, 3)


def onda(grade: np.ndarray) -> dict[str, str]:
    """O título Atividade: quanto mais alta a onda, mais contribuições na semana."""
    u = suaviza(grade.sum(0))
    u = u / max(u.max(), 5)
    x = np.linspace(0, 1, len(u))
    return titulo("Atividade", "contribuições por semana no último ano",      # base na linha do texto
                  lambda v, _: 2 * float(np.interp(v, x, u)) - .6, agua=True)


# Difusão --------------------------------------------------------------

SUB = 6                                          # subdivisões da malha por célula
LADO = .82                                       # lado do quadradinho / passo da grade
ESPALHA = [0, .16, .34, .58, .88, 1.24, 1.7]     # √(2Dt) em células, um por quadro
CICLO = 18                                       # segundos
PARA, SOBE, FICA = .16, .44, .10                 # frações do ciclo; o resto é a volta


def raiz3(u, maximo: float):
    """Escala de cor: raiz cúbica, para um dia com 1 contribuição ainda aparecer."""
    return np.cbrt(np.clip(u, 0, None) / max(maximo, 1))


def cor_agua(t: float) -> str:
    """tema.abismo com o zero na cor da célula vazia, e não na cor do fundo."""
    k = min(t * (len(T.ABISMO) - 1), 1)
    a, b = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (T.PAINEL, T.abismo(t)))
    return "#%02x%02x%02x" % tuple(round(p + (q - p) * k) for p, q in zip(a, b))


def difunde(u0: np.ndarray, espalha: float) -> np.ndarray:
    """Resolve u_t = D∇²u com fluxo nulo na borda, exata no tempo, até √(2Dt) = espalha.

    Na base de cossenos o laplaciano discreto de 5 pontos é diagonal, então cada modo
    só decai por exp(-λDt). A solução continua positiva e conserva a soma de u.
    """
    for eixo in (0, 1):
        n = u0.shape[eixo]
        k = np.arange(n)
        base = np.cos(np.pi * np.outer(k, k + .5) / n) * np.sqrt(np.where(k, 2, 1) / n)[:, None]
        decai = np.exp(-(1 - np.cos(np.pi * k / n)) * (espalha * SUB) ** 2)
        nucleo = base.T @ (decai[:, None] * base)
        u0 = nucleo @ u0 if eixo == 0 else u0 @ nucleo
    return np.clip(u0, 0, None)


def condicao_inicial(grade: np.ndarray) -> np.ndarray:
    """Quadradinhos de lado LADO com a contagem do dia; zero nos vãos entre eles."""
    borda = (np.arange(SUB + 1) / SUB - .5) / (LADO / 2)
    cobre = np.clip((np.minimum(borda[1:], 1) - np.maximum(borda[:-1], -1))
                    / (borda[1] - borda[0]), 0, 1)
    return np.kron(grade, np.outer(cobre, cobre))


def png(indices: np.ndarray) -> str:
    """PNG de 8 bits com a paleta da água, em base64 (só biblioteca padrão)."""
    def bloco(tipo: bytes, dados: bytes) -> bytes:
        return (struct.pack(">I", len(dados)) + tipo + dados
                + struct.pack(">I", zlib.crc32(tipo + dados)))
    a, l = indices.shape
    x = indices.astype(np.int16)
    esq = np.pad(x, ((0, 0), (1, 0)))[:, :-1]
    cima = np.pad(x, ((1, 0), (0, 0)))[:-1]
    filtros = [x, x - esq, x - cima, x - (esq + cima) // 2]
    linhas = []
    for i in range(a):
        custo = [np.abs((f[i] + 128) % 256 - 128).sum() for f in filtros]
        n = int(np.argmin(custo))
        linhas.append(bytes([n]) + (filtros[n][i] % 256).astype(np.uint8).tobytes())
    paleta = bytes.fromhex("".join(cor_agua(i / 255)[1:] for i in range(256)))
    dados = (b"\x89PNG\r\n\x1a\n" + bloco(b"IHDR", struct.pack(">IIBBBBB", l, a, 8, 3, 0, 0, 0))
             + bloco(b"PLTE", paleta) + bloco(b"IDAT", zlib.compress(b"".join(linhas), 9))
             + bloco(b"IEND", b""))
    return base64.b64encode(dados).decode()


def quadros(grade: np.ndarray) -> list[np.ndarray]:
    """A solução em cada instante de ESPALHA, já convertida em índices da paleta."""
    u0, saida = condicao_inicial(grade), []
    for e in ESPALHA[1:] if grade.any() else ():
        u = difunde(u0, e)
        if e >= .5:                              # campo já suave: metade da resolução basta
            u = u.reshape(u.shape[0] // 2, 2, u.shape[1] // 2, 2).mean((1, 3))
        saida.append(np.rint(255 * np.clip(raiz3(u, grade.max()), 0, 1)).astype(np.uint8))
    return saida


def compasso() -> str:
    """CSS da difusão: cada quadro entra por cima do anterior e sai na ordem inversa."""
    frac = np.array(ESPALHA) / ESPALHA[-1]
    ida = (PARA + SOBE * frac) * 100
    volta = (PARA + SOBE + FICA + (1 - PARA - SOBE - FICA) * (1 - frac)) * 100
    return "".join(f"@keyframes q{k}{{0%,{num(ida[k - 1])}%{{opacity:0}}{num(ida[k])}%,{num(volta[k])}%"
                   f"{{opacity:1}}{num(volta[k - 1])}%,100%{{opacity:0}}}}"
                   f".q{k}{{animation:q{k} {CICLO}s linear infinite}}" for k in range(1, len(frac)))


def tanque(grade: np.ndarray, campos: list[np.ndarray], a: int, b: int,
           x: float, y: float, p: float) -> tuple[str, str]:
    """Semanas a..b do calendário, com a água por cima. Devolve (svg, defs)."""
    n, largo, alto = b - a, (b - a) * p, 7 * p
    s, r = p * LADO, p * .16
    f = (p - s) / 2
    l, r1 = num(s - 2 * r, 1), num(r, 1)
    celula = (f"h{l}q{r1} 0 {r1} {r1}v{l}q0 {r1}-{r1} {r1}h-{l}q-{r1} 0-{r1}-{r1}v-{l}q0-{r1} {r1}-{r1}z")

    def em(i: int, j: int) -> str:
        return f"M{num(x + j * p + f + r, 1)} {num(y + i * p + f, 1)}{celula}"
    # fileira de células vazias repetida 7 vezes, dias ativos por cima
    svg = (f'<path id="fila{a}" fill="{T.PAINEL}" d="{"".join(em(0, j) for j in range(n))}"/>'
           + "".join(f'<use href="#fila{a}" y="{num(i * p)}"/>' for i in range(1, 7))
           + "".join(f'<path fill="{cor_agua(raiz3(grade[i, a + j], grade.max()))}" d="{em(i, j)}"/>'
                     for i, j in np.argwhere(grade[:, a:b])))
    if campos:
        svg += f'<g clip-path="url(#campo{a})">'
        for k, c in enumerate(campos, 1):
            sub = c.shape[0] // 7
            svg += (f'<image class="q{k}" opacity="0" x="{num(x)}" y="{num(y)}" width="{num(largo)}" '
                    f'height="{num(alto)}" preserveAspectRatio="none" '
                    f'href="data:image/png;base64,{png(c[:, a * sub:b * sub])}"/>')
        # malha dos vãos: fica por cima da água e mantém o calendário reconhecível
        svg += (f'</g><path fill="{T.FUNDO}" fill-opacity=".62" fill-rule="evenodd" '
                f'd="M{num(x - 1)} {num(y - 1)}h{num(largo + 2)}v{num(alto + 2)}h{num(-largo - 2)}z'
                f'{"".join(em(i, j) for i, j in np.ndindex(7, n))}"/>')
    return svg, (f'<clipPath id="campo{a}"><rect x="{num(x)}" y="{num(y)}" width="{num(largo)}" '
                 f'height="{num(alto)}" rx="4"/></clipPath>')


TITULO_DIFUSAO = "Contribuições no GitHub se espalhando pela equação do calor"


def desc_difusao(total: int) -> str:
    return (f"Calendário com {inteiro(total)} contribuições no último ano, usado como condição "
            "inicial da equação de difusão.")


def rotulo(total: int) -> str:
    return "contribuição no último ano" if total == 1 else "contribuições no último ano"


def difusao(grade: np.ndarray, domingos: list[date], campos: list[np.ndarray]) -> str:
    W, H, margem, topo = T.LARGURA, 222, 32, 76
    p = (W - 2 * margem) / len(domingos)
    total = int(grade.sum())
    s, defs = tanque(grade, campos, 0, len(domingos), margem, topo, p)
    n = inteiro(total)
    s += T.texto(n, margem, 49, 38, T.GELO, "titulo")
    s += T.texto(rotulo(total), margem + T.largura(n, 38, "titulo") + 10, 49, 18, T.SUAVE)
    for j, mes in marcos(domingos):
        s += T.texto(mes, margem + (j + .09) * p, topo + 7 * p + 21, 15, T.SUAVE)
    return T.svg(W, H, s, TITULO_DIFUSAO, desc_difusao(total), compasso() if total else "", defs)


def difusao_celular(grade: np.ndarray, domingos: list[date], campos: list[np.ndarray]) -> str:
    """O mesmo ano em duas fileiras. A solução é a da grade inteira, só o desenho é cortado."""
    W, margem = T.MEIA, 22
    n, total = len(domingos), int(grade.sum())
    meses = marcos(domingos)
    corte = min((j for j, _ in meses), key=lambda j: abs(j - n / 2))
    if abs(corte - n / 2) > 3:
        corte = n // 2
    p = (W - 2 * margem) / max(corte, n - corte)
    q = inteiro(total)
    s = T.texto(q, margem, 58, 50, T.GELO, "titulo")
    s += T.texto(rotulo(total), margem + T.largura(q, 50, "titulo") + 10, 58, 20, T.SUAVE)
    y, defs = 84, ""
    for a, b in ((0, corte), (corte, n)):
        parte, d = tanque(grade, campos, a, b, margem, y, p)
        s, defs = s + parte, defs + d
        for j, mes in meses:
            if a <= j < b - 1:
                s += T.texto(mes, margem + (j - a + .09) * p, y + 7 * p + 24, 20, T.SUAVE)
        y += 7 * p + 44
    return T.svg(W, round(y + 2), s, TITULO_DIFUSAO, desc_difusao(total), compasso() if total else "", defs)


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
    grade, domingos = organiza(resposta)
    campos = quadros(grade)
    prontos = {
        **onda(grade),
        "difusao.svg": difusao(grade, domingos, campos),
        "difusao-celular.svg": difusao_celular(grade, domingos, campos),
    }
    for nome, conteudo in prontos.items():           # só grava depois que tudo deu certo
        T.salvar(nome, conteudo)


if __name__ == "__main__":
    try:
        principal()
    except (RuntimeError, OSError, KeyError, TypeError, ValueError) as erro:
        sys.exit(f"erro: {erro}. Nada foi gravado.")
