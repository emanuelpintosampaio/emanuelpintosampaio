"""Cards dos projetos e títulos de seção.

Cada desenho sai de uma equação ou de um resultado publicado no repositório
que o card representa. Uso: python scripts/projetos.py
"""
from __future__ import annotations

import json
import math

from tema import (AZUL, CIANO, ELETRICO, ESPUMA, FUNDO, GELO, LARGURA, LINHA, MEIA, RAIO, RAIZ,
                  SUAVE, TINTA, abismo, largura, salvar, svg, texto)

ALTURA = 180                  # painel dos cards
RESPIRO = 12                  # margem transparente embaixo de cada card
X0 = 200                      # onde começa a arte de cada card


# --------------------------------------------------------------------------- utilidades
def caminho(pontos, fecha=False) -> str:
    """Lista de pontos (x, y) para o atributo d de um <path>."""
    d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pontos)
    return d + ("Z" if fecha else "")


def linha(x1, y1, x2, y2, cor=LINHA, esp=1.0, extra="") -> str:
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{cor}" stroke-width="{esp}" {extra}/>')


def curva(d, cor=CIANO, esp=1.5, extra="") -> str:
    return f'<path d="{d}" fill="none" stroke="{cor}" stroke-width="{esp}" {extra}/>'


def ponto(x, y, r, cor=GELO, extra="") -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{cor}" {extra}/>'


def brilho(nome="halo", forca=1.0) -> str:
    """Halo radial: AZUL no meio, transparente na borda."""
    paradas = ((0, .95), (.45, .38), (1, 0))
    return f'<radialGradient id="{nome}">' + "".join(
        f'<stop offset="{o}" stop-color="{AZUL}" stop-opacity="{v * forca:.2f}"/>'
        for o, v in paradas) + "</radialGradient>"


def degrade(nome, de, ate, vertical=True) -> str:
    """Degradê do AZUL entre duas opacidades."""
    return (f'<linearGradient id="{nome}" x1="0" y1="0" x2="{int(not vertical)}" y2="{int(vertical)}">'
            f'<stop offset="0" stop-color="{AZUL}" stop-opacity="{de}"/>'
            f'<stop offset="1" stop-color="{AZUL}" stop-opacity="{ate}"/></linearGradient>')


def halo(x, y, r, nome="halo") -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="url(#{nome})"/>'


def cartao(arquivo, titulo, frase, arte, alt, defs="", cheio=False):
    """Card de projeto: o desenho, o nome e uma linha. cheio=True pinta o painel de AZUL.

    Embaixo sobram RESPIRO unidades transparentes, para os cards não encostarem quando
    ficam empilhados no celular.
    """
    fundo, borda, sutil = (AZUL, ELETRICO, ESPUMA) if cheio else (FUNDO, LINHA, SUAVE)
    moldura = f'x=".5" y=".5" width="{MEIA - 1}" height="{ALTURA - 1}" rx="{RAIO}"'
    defs += (f'<clipPath id="painel"><rect {moldura}/></clipPath>'
             f'<linearGradient id="veu"><stop offset="0" stop-color="{fundo}"/>'
             f'<stop offset="1" stop-color="{fundo}" stop-opacity="0"/></linearGradient>')
    corpo = (f'<rect {moldura} fill="{fundo}"/><g clip-path="url(#painel)">{arte}'
             f'<rect x="1" y="1" width="{X0 - 1}" height="{ALTURA - 2}" fill="{fundo}"/>'
             f'<rect x="{X0 - .5}" y="1" width="64" height="{ALTURA - 2}" fill="url(#veu)"/></g>'
             f'<rect {moldura} fill="none" stroke="{borda}"/>'
             + texto(titulo, 26, 128, 32, TINTA, "titulo") + texto(frase, 27, 153, 16, sutil))
    salvar(f"projetos/{arquivo}.svg",
           svg(MEIA, ALTURA + RESPIRO, corpo, titulo, alt, "", defs, painel=False))


# --------------------------------------------------------------------------- 1. TCC
def tcc():
    """Massa de CO2 na gota de 30 µm (E2 e E5 do TCC): o vão é o preço de simplificar a física."""
    dados = json.loads((RAIZ / "scripts" / "dados" / "tcc_curvas.json").read_text())
    def pontos(nome):
        d = dados[nome]
        return [(170 + 78 * (math.log10(t) + 1.6), 258 - 152e15 * m)
                for t, m in zip(d["t"], d["m"]) if t > .025]
    completo, simples = pontos("E2_30"), pontos("E5_30")
    a = f'<path d="{caminho(completo + simples[::-1], True)}" fill="{ESPUMA}" fill-opacity=".28"/>'
    a += curva(caminho(simples), ESPUMA, 1.8, 'stroke-dasharray="6 5" opacity=".9"')
    a += curva(caminho(completo), ESPUMA, 3, 'stroke-linecap="round"')
    a += ponto(*completo[-1], 5.5, ESPUMA)
    cartao("tcc", "TCC", "Gotas de espuma do mar", a,
           "Massa de CO2 em uma gota de 30 micrômetros: o modelo completo e o simplificado andam "
           "juntos e se separam no fim.", cheio=True)


# --------------------------------------------------------------------------- 2. Slides
def slides():
    """Um passo de Euler e um de SSPRK3 em y' = t/2, y(2) = 1, passo 2 (cena dos slides)."""
    def X(t):
        return X0 + 6 + (t - 1.13) * 66
    def Y(v):
        return 186 - v * 38
    def f(t, _):
        return t / 2
    t0, y0, h = 2, 1, 2
    k1 = f(t0, y0)
    y2 = y0 + h * k1                          # também é o passo de Euler
    k2 = f(t0 + h, y2)
    y3 = y0 + h / 4 * (k1 + k2)
    k3 = f(t0 + h / 2, y3)
    yf = y0 + h / 6 * (k1 + k2) + 2 * h / 3 * k3
    ts = [.95 + i * .1 for i in range(39)]
    def solucao(c):
        return caminho([(X(t), Y(t * t / 4 + c)) for t in ts])
    a = "".join(curva(solucao(c / 2), LINHA, 1) for c in range(-6, 8) if c)
    a += curva(solucao(0), CIANO, 2) + halo(X(4), Y(yf), 42)
    a += linha(X(t0), Y(y0), X(4), Y(y2), GELO, 1.3, 'stroke-dasharray="5 4"')
    a += linha(X(4), Y(y2), X(4), Y(yf), SUAVE, 1, 'stroke-dasharray="2 3"')
    for t, v, k, m in ((t0, y0, k1, .33), (4, y2, k2, .17), (3, y3, k3, .24)):
        a += linha(X(t - m), Y(v - k * m), X(t + m), Y(v + k * m), ESPUMA, 2.2, 'stroke-linecap="round"')
        a += ponto(X(t), Y(v), 4.5, GELO)
    a += ponto(X(4), Y(yf), 6, ESPUMA)
    a += (f'<circle r="3" fill="{ESPUMA}" opacity=".9"><animateMotion dur="14s" repeatCount="indefinite" '
          f'path="{solucao(0)}"/></circle>')
    cartao("tcc-apresentacao", "Slides", "A defesa, em Manim", a,
           "Um passo de Euler e um de SSPRK3 a partir do mesmo ponto: Euler segue a tangente e sai da "
           "solução; SSPRK3 combina três inclinações e cai sobre ela.", brilho(forca=.8))


# --------------------------------------------------------------------------- 3. IC1
# raio (µm), massa final de CO2 em mol com r e T variando e com r e T constantes (relatório da IC1)
GOTAS = [(30, 2.957e-16, 1.735e-15), (100, 5.744e-14, 6.427e-14),
         (250, 9.485e-13, 1.004e-12), (500, 7.926e-12, 8.001e-12)]


def nivel(fracao: float) -> float:
    """Altura do líquido, de 0 a 2, em uma esfera de raio 1 com essa fração do volume."""
    a, b = 0.0, 2.0
    for _ in range(50):
        m = (a + b) / 2
        a, b = (m, b) if m * m * (3 - m) / 4 < fracao else (a, m)
    return a


def ic1():
    """Gotas em escala; o nível de cada uma é a fração da massa de CO2 que sobra."""
    escala = .17
    pos = {30: (268, 34), 100: (332, 38), 250: (276, 104), 500: (384, 122)}
    a = halo(*pos[30], 34)
    for raio, m, m0 in GOTAS:
        (x, y), r = pos[raio], raio * escala
        h = nivel(m / m0) * r
        ys, w = y + r - h, math.sqrt(h * (2 * r - h))
        a += (f'<path d="M{x - w:.2f} {ys:.2f}A{r:.2f} {r:.2f} 0 {int(h > r)} 0 {x + w:.2f} {ys:.2f}Z" '
              f'fill="{ESPUMA if raio == 30 else "url(#agua)"}"/>')
        a += (f'<circle cx="{x}" cy="{y}" r="{r:.1f}" fill="none" stroke-width="1.4" '
              f'stroke="{ESPUMA if raio == 30 else CIANO}"/>')
    cartao("ic1", "IC1", "Gotas de 30 a 500 µm", a,
           "Gotas de 30, 100, 250 e 500 micrômetros em escala; o nível de cada uma é a fração da massa "
           "de CO2 que sobra quando o raio e a temperatura variam.", brilho() + degrade("agua", .85, .15))


# --------------------------------------------------------------------------- 4. IC2
def ic2():
    """O tempo desce: a temperatura dá 10 passos (esquerda) para cada passo de r e m (direita)."""
    passo, sub, x, n = 140, 10, 290, 3        # n passos no trajeto; só o do meio aparece inteiro
    y0 = 20 - passo
    grande = f"M{x} {y0}" + f"a104 {passo / 2} 0 0 1 0 {passo}" * n
    pequeno = f"M{x} {y0}" + f"a15 {passo / 2 / sub} 0 0 0 0 {passo / sub}" * (n * sub)
    a = halo(x + 40, 90, 96)
    a += f'<path d="{grande}" fill="{AZUL}" fill-opacity=".2" stroke="{CIANO}" stroke-width="1.8"/>'
    a += f'<path d="{pequeno}" fill="{AZUL}" fill-opacity=".35" stroke="{GELO}" stroke-width="1.5"/>'
    a += linha(x, 0, x, ALTURA, ELETRICO, 1)
    a += "".join(ponto(x, y0 + i * passo / sub, 2, GELO) for i in range(9, 22))
    a += ponto(x, y0 + passo, 4.5, ESPUMA) + ponto(x, y0 + 2 * passo, 4.5, ESPUMA)
    # a mesma ordem do algoritmo: primeiro os 10 subpassos de T, depois o passo de r e m
    tempos, rapido, lento = ["0"], ["0"], ["0"]
    for i in range(n):
        tempos += [f"{(i + .7) / n:.4f}", f"{(i + 1) / n:.4f}"]
        rapido += [f"{(i + 1) / n:.4f}"] * 2
        lento += [f"{i / n:.4f}", f"{(i + 1) / n:.4f}"]
    for d, chaves, r in ((pequeno, rapido, 4), (grande, lento, 6.5)):
        a += (f'<circle r="{r}" fill="{ESPUMA}"><animateMotion dur="21s" begin="-9.6s" repeatCount="indefinite" '
              f'calcMode="linear" keyTimes="{";".join(tempos)}" keyPoints="{";".join(chaves)}" path="{d}"/></circle>')
    cartao("ic2", "IC2", "Runge-Kutta e subpassos", a,
           "Dez arcos pequenos, os subpassos da temperatura, para cada arco grande, o passo do raio e da "
           "massa.", brilho(forca=.6))


# --------------------------------------------------------------------------- 5. Titanic
# modelo, validação cruzada (%), Kaggle (%), do README
MODELOS = [("Mulher sobrevive", 78.7, 76.555), ("Regressão logística", 83.6, 76.794),
           ("Random Forest ajustado", 83.9, 77.033), ("Gradient Boosting", 84.5, 76.315),
           ("Random Forest raso", 83.2, 77.751)]


def titanic():
    """Cada linha é um modelo: da validação cruzada à nota do Kaggle, na mesma escala."""
    xa, xb = 286, 396
    def y(p):
        return 26 + (84.5 - p) * 15.4
    a = halo(xb, y(77.751), 44) + linha(xa, 16, xa, 164, LINHA, 1) + linha(xb, 16, xb, 164, LINHA, 1)
    for nome, v, k in MODELOS:
        cor, esp = {"Random Forest raso": (ESPUMA, 2.8), "Gradient Boosting": (CIANO, 2)}.get(nome, (ELETRICO, 1.2))
        a += linha(xa, y(v), xb, y(k), cor, esp) + ponto(xa, y(v), 3.2, cor)
        a += ponto(xb, y(k), 5.5 if esp > 2.5 else 3.2, cor)
    cartao("titanic", "Titanic", "Machine learning no Kaggle", a,
           "Cinco modelos, da validação cruzada à nota no Kaggle: o melhor na validação foi o pior no "
           "Kaggle, e um mais simples venceu.", brilho())


# --------------------------------------------------------------------------- 6. Clima
# Correlação da temperatura com a do mês seguinte, ERA5, 14°S a 40°S e 67°W a 43°W, 1 grau.
# Cada algarismo n é a faixa de 0,n a 0,(n+1), lida de results/figures/cinco_variaveis.png.
MEMORIA = """
3333333333333443344444445 2222223233333333333344455 3322222222333332233334444
4422222222233322233334444 4442222222223332222223344 3442111222223322222222343
3442111222233322122222333 3332111222233222122222223 3331111112223222222222223
2321111111222222222222223 3311111111112222222123444 3211111111111222222244444
3111111111111112111444444 3211111111111111122444444 1111121111111111111434444
1211221111111111113334444 2211221111111111133333444 1211211111111111233333444
1111111111111113333333444 2111111111111123333334444 2111111111111133333333444
2222211111222343333333334 2211111111233443333333333 2221211111133543333333333
2222111111335643323333333 2222121223335543323333333 2222133333445543333333333
""".split()

# Litoral de Natural Earth 1:50m, simplificado; centésimos de grau a oeste e a sul
COSTA = """6232,3995 6213,3983 6208,3946 6218,3938 6205,3937 6230,3924 6233,3880 6160,3900 6111,3899
5983,3884 5818,3844 5755,3809 5740,3774 5667,3685 5675,3635 5708,3630 5734,3603 5735,3572 5716,3551
5717,3536 5776,3489 5828,3468 5853,3430 5839,3419 5855,3366 5842,3311 5825,3308 5817,3296 5820,3247
5809,3297 5836,3318 5844,3372 5840,3391 5783,3448 5717,3445 5686,3468 5619,3491 5567,3478 5490,3493
5417,3467 5379,3438 5342,3378 5265,3314 5213,3217 5219,3189 5197,3138 5146,3105 5136,3067 5128,3075
5116,3036 5128,3024 5130,3003 5102,3037 5056,3025 5058,3044 5072,3043 5069,3070 5094,3090 5098,3109
5116,3112 5127,3148 5189,3187 5206,3183 5204,3211 5092,3126 5030,3043 4975,2936 4927,2887 4880,2858
4862,2808 4864,2756 4855,2720 4868,2670 4865,2641 4875,2627 4862,2618 4858,2594 4867,2584 4855,2582
4840,2560 4869,2549 4873,2537 4848,2544 4840,2527 4819,2531 4820,2542 4793,2517 4791,2507 4799,2504
4687,2424 4597,2380 4546,2380 4533,2360 4495,2338 4462,2332 4464,2306 4387,2291 4368,2301 4397,2306
4390,2310 4322,2299 4323,2275 4309,2272 4308,2290 4296,2297 4204,2295"""


# Fronteiras terrestres de Natural Earth 1:50m, na mesma notação
FRONTEIRAS = """5337,3374 5353,3366 5353,3317 5316,3268 5360,3240 5376,3206 5525,3123 5560,3085 5581,3103
5600,3085 5683,3011 5721,3028 5761,3019|6719,2282 6788,2282 6808,2198|5841,3394 5838,3314
5813,3298 5820,3247 5819,3192 5781,3086 5787,3059 5761,3019 5589,2837 5569,2838 5573,2820
5510,2787 5483,2755 5384,2712 5367,2623 5389,2567 5415,2552 5462,2558|6269,1299 6212,1316
6179,1353 6108,1349 6051,1379 6027,1509 6058,1510 6024,1548 6018,1627 5835,1628 5848,1670
5840,1723 5783,1751 5750,1821 5772,1904 5813,1974 5786,1998 5816,2016 5783,2100 5796,2211
5694,2227 5645,2208 5585,2231 5562,2267 5542,2395 5519,2402 5463,2381 5424,2405 5462,2558
5483,2665 5543,2701 5571,2741 5616,2732 5644,2755 5860,2731 5862,2713 5819,2663 5811,2618
5757,2553 5764,2533 5989,2409 6103,2376 6193,2306 6265,2223 6228,2107 6228,2056 6176,1965
6001,1930 5909,1929 5818,1982 5816,2016|6265,2223 6283,2200 6392,2203 6433,2283 6461,2223
6577,2210 6622,2180 6637,2211 6671,2222 6719,2282"""


def clima():
    """Mapa de memória da temperatura: quanto mais claro, mais um mês repete o anterior."""
    lado = (MEIA - X0) / 25             # a grade sangra em cima e embaixo
    x0, sobe = MEIA - 25 * lado, 6 * lado
    tom = {1: .13, 2: .26, 3: .42, 4: .62, 5: .84, 6: 1}
    tintas = {}
    for i, fila in enumerate(MEMORIA):
        for j, n in enumerate(fila):
            opacidade = min(1, j / 4)          # as colunas da borda somem no fundo
            tintas.setdefault((int(n), opacidade), []).append(
                f"M{x0 + j * lado + .45:.1f} {i * lado - sobe + .45:.1f}h{lado - .9:.1f}v{lado - .9:.1f}h-{lado - .9:.1f}z")
    a = "".join(f'<path d="{"".join(ds)}" fill="{abismo(tom[n])}" opacity="{o:.1f}"/>'
                for (n, o), ds in sorted(tintas.items()))

    def tracado(dados):
        for trecho in dados.split("|"):
            pares = (p.split(",") for p in trecho.split())
            yield caminho([(x0 + (67.5 - int(o) / 100) * lado, (int(s) / 100 - 13.5) * lado - sobe) for o, s in pares])
    a += curva("".join(tracado(FRONTEIRAS)), GELO, 1, 'opacity=".4" stroke-linejoin="round" clip-path="url(#dados)"')
    a += curva("".join(tracado(COSTA)), ESPUMA, 1.8, 'stroke-linejoin="round"')
    cartao("clima", "Clima", "Memória e El Niño", a,
           "Mapa do Sudeste da América do Sul em células de 1 grau, ERA5 de 1979 a 2025: quanto mais "
           "clara a célula, mais a temperatura de um mês lembra a do anterior.",
           f'<clipPath id="dados"><rect x="{x0:.1f}" width="{25 * lado:.1f}" height="{ALTURA}"/></clipPath>')


# --------------------------------------------------------------------------- títulos de seção
# nome: (assunto, função de u em [0, 1] e do número de ondas n, com valores em [-1, 1],
#        ondas no computador, ondas no celular, u do ponto marcado)
TITULOS = {
    "Sobre": ("uma oscilação amortecida", lambda u, n: math.exp(-6 * u) * math.cos(2 * math.pi * n * u),
              8.3, 5, lambda n: 1 / n),
    "Projetos": ("uma curva logística", lambda u, n: 2 / (1 + math.exp(-n * (u - .5))) - 1,
                 26, 16, lambda n: .5),
}


def titulo(nome, assunto, f, ondas=0, ondas_cel=0, marca=None, agua=False) -> dict[str, str]:
    """Título e um fio de separação que é o gráfico de uma função ligada ao assunto.

    Devolve {arquivo: svg}: computador e celular, tema escuro e claro. agua=True enche o
    gráfico até a base e põe um ponto percorrendo a curva.
    """
    prontos = {}
    temas = (("", TINTA, CIANO, ESPUMA), ("-claro", "#0B1220", AZUL, AZUL))
    for celular in (False, True):
        larg, alt, tam, base, eixo, amp, esp, n = (
            (MEIA, 56, 36, 41, 29, 16, 2.2, ondas_cel) if celular else (LARGURA, 70, 38, 48, 37, 19, 1.5, ondas))
        xa, xb = largura(nome, tam, "titulo") + (18 if celular else 24), larg - 5
        raio = 4.6 if celular else 3.6
        pontos = [(xa + (xb - xa) * i / 900, eixo - amp * f(i / 900, n)) for i in range(901)]
        for sufixo, tinta, traco, realce in temas:
            corpo, d, defs, estilo = texto(nome, 0, base, tam, tinta, "titulo"), caminho(pontos), "", ""
            if agua:
                fundo = max(y for _, y in pontos)
                corpo += f'<path d="{d}V{fundo:.1f}H{xa:.1f}Z" fill="url(#agua)"/>'
                defs, estilo = degrade("agua", .9, .1), "@media (prefers-reduced-motion:reduce){.ponto{display:none}}"
            corpo += curva(d, traco, esp, 'id="fio" stroke-linejoin="round" stroke-linecap="round"' if agua
                           else 'stroke-linejoin="round" stroke-linecap="round"')
            if agua:
                corpo += (f'<circle class="ponto" r="{raio}" fill="{realce}"><animateMotion dur="16s" '
                          'repeatCount="indefinite"><mpath href="#fio"/></animateMotion></circle>')
            elif marca:
                u = marca(n)
                corpo += ponto(xa + (xb - xa) * u, eixo - amp * f(u, n), raio, realce)
            prontos[f"titulos/{nome.lower()}{'-celular' if celular else ''}{sufixo}.svg"] = svg(
                larg, alt, corpo, nome, f"{nome}, com o gráfico de {assunto}.", estilo, defs, painel=False)
    return prontos


def titulos():
    """O título Atividade usa dados do dia e sai de estatisticas.py."""
    for nome, tema in TITULOS.items():
        for arquivo, conteudo in titulo(nome, *tema).items():
            salvar(arquivo, conteudo)


if __name__ == "__main__":
    for desenha in (tcc, slides, ic1, ic2, titanic, clima, titulos):
        desenha()
