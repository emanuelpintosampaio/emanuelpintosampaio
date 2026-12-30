"""Gota de água transparente, por traçado de raios.

Cada pixel é um raio que reflete na superfície, refrata (n = 1,333), atravessa a gota,
às vezes reflete por dentro, e sai para o céu ou o mar: por isso o horizonte aparece
invertido dentro dela. As partículas seguem o vórtice esférico de Hill, a circulação
interna de uma gota em queda. O laço fecha sem salto.

    python3 scripts/gota.py              gera assets/gota.webp e gota-parada.webp
    python3 scripts/gota.py quadro 0 x.png
"""
import sys
from math import tau
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw

import tema
from oceano import anima, webp

LARG, ALT, ESC, SUB = 440, 340, 2, 2       # unidades, pixels por unidade, subamostras
QUADROS = 120
N_AGUA = 1.333
CX, CY, R = 214, 170, 126                  # centro e raio da gota

cor = lambda h: (np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255) ** 2.2
FUNDO, AZUL, ELETRICO, CIANO, GELO, ESPUMA = map(cor, (
    tema.FUNDO, tema.AZUL, tema.ELETRICO, tema.CIANO, tema.GELO, tema.ESPUMA))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# Mundo em volta -------------------------------------------------------------
# x para a direita, y para cima, z para o observador
JANELA = unit((-.60, .69, .40))                       # luz de estúdio: o reflexo no alto, à esquerda
SOL = unit((-.44, .42, -.79))                         # luz atrás: atravessa e sai embaixo, à direita
CONTRA = unit((.60, -.45, -.66))                      # a mesma ideia, fraca, do lado oposto


def suave(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def ambiente(d, t):
    """Luz que chega da direção d. Quase tudo é noite: o centro da gota fica transparente
    e a borda, que desvia mais os raios, busca a luz dos lados."""
    x, y, z = d[..., 0:1], d[..., 1:2], d[..., 2:3]
    az = np.arctan2(x, -z)
    # horizonte: um fio de luz sobre o mar, com ondulação embaixo
    mar = np.clip(-y, 0, 1)
    onda = (np.sin(7 / (mar + .12) + 3 * az + tau * t) + np.sin(4.1 / (mar + .12) - 4 * az - tau * t)) / 2
    luz = (AZUL * .055 * np.exp(-np.abs(y) / .22) + ELETRICO * .10 * np.exp(-np.abs(y) / .035)
           + CIANO * .20 * np.clip(onda, 0, 1) ** 4 * np.exp(-mar / .30) * suave(mar, 0, .06))
    # luz lateral: cresce com o ângulo em relação ao eixo de visão
    lado = suave(-z, .66, .08) * suave(z, .60, .05)
    giro = np.arctan2(y, x)
    faixa = .55 + .45 * np.cos(2 * (giro - 2.36))
    dobra = .80 + .20 * np.sin(5 * giro + 9 * z + 1.3 * np.sin(tau * t))
    luz = luz + lado * faixa * dobra * (AZUL * 1.15 + CIANO * .42)
    luz = luz + suave(-z, .30, .02) * suave(z, .5, 0) * (.35 + faixa) * (AZUL * 1.1 + CIANO * .75)
    # luzes fortes
    for l, a, i, c in ((SOL, .0035, 9, ESPUMA), (SOL, .022, .85, CIANO), (SOL, .09, .22, AZUL + ELETRICO),
                       (CONTRA, .010, .8, GELO), (CONTRA, .07, .25, ELETRICO)):
        luz = luz + c * i * np.exp(((d @ l)[..., None] - 1) / a)
    u = unit(np.cross(JANELA, (0, 1, 0)))
    v = np.cross(u, JANELA)
    a, b = (d @ u)[..., None], (d @ v)[..., None]
    a, b = a * .82 + b * .57, b * .82 - a * .57                     # janela inclinada, com travessa
    vidro = (suave(np.abs(a), .25, .20) * suave(np.abs(b), .15, .10) * suave(np.abs(a + .05), .006, .022)
             * ((d @ JANELA)[..., None] > 0))
    return luz + ESPUMA * 60 * vidro


def fresnel(c1, n1, n2):
    """Fração refletida (média das duas polarizações) e cosseno do raio refratado."""
    s2 = (n1 / n2) ** 2 * (1 - c1 ** 2)
    c2 = np.sqrt(np.clip(1 - s2, 0, 1))
    rs = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2 + 1e-9)
    rp = (n1 * c2 - n2 * c1) / (n1 * c2 + n2 * c1 + 1e-9)
    return np.where(s2 >= 1, 1, (rs ** 2 + rp ** 2) / 2), c2


def refrata(d, n, c1, c2, eta):
    return unit(eta * d + (eta * c1 - c2) * n)


def esfera(x, y, t):
    """Luz e opacidade de uma gota de raio 1 vista de frente, nos pontos (x, y)."""
    z = np.sqrt(np.clip(1 - x ** 2 - y ** 2, 0, 1))
    n = np.stack([x, y, z], -1)
    d = np.broadcast_to(np.array([0, 0, -1.]), n.shape)
    c1 = z[..., None]
    f, c2 = fresnel(c1, 1, N_AGUA)
    luz = f * ambiente(d + 2 * c1 * n, t)
    dentro = refrata(d, n, c1, c2, 1 / N_AGUA)
    peso, p = 1 - f, n
    for _ in range(3):                      # atravessa, sai em parte e reflete por dentro
        corda = -2 * (dentro * p).sum(-1, keepdims=True)
        p = p + corda * dentro
        ci = np.clip((dentro * p).sum(-1, keepdims=True), 0, 1)
        fi, cf = fresnel(ci, N_AGUA, 1)
        fora = refrata(dentro, -p, ci, cf, N_AGUA)
        peso = peso * np.exp(-corda * np.array([.30, .12, .03]))     # a água come o vermelho
        luz = luz + peso * (1 - fi) * ambiente(fora, t)
        peso = peso * fi
        dentro = dentro - 2 * ci * p
    return luz


# Partículas em suspensão ----------------------------------------------------
def orbita(rho0, passos=2400):
    """Linha de corrente fechada do vórtice de Hill que passa por (rho0, 0), em tempo igual."""
    p, h, pts = np.array([rho0, 0.]), .01, []
    v = lambda q: np.array([q[0] * q[1], 1 - q[1] ** 2 - 2 * q[0] ** 2])
    for _ in range(passos):
        pts.append(p)
        k1 = v(p); k2 = v(p + h / 2 * k1); k3 = v(p + h / 2 * k2); k4 = v(p + h * k3)
        q = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if len(pts) > 20 and (p[1] < 0) != (q[1] < 0) and (q[0] - .70711) * (rho0 - .70711) > 0:
            break
        p = q
    pts = np.array(pts)
    s = np.linspace(0, len(pts), 256, endpoint=False)
    return np.stack([np.interp(s, np.arange(len(pts) + 1), np.append(pts[:, i], pts[0, i])) for i in (0, 1)], -1)


def particulas():
    """(órbita, azimute, fase, tamanho, brilho); cada trio troca de lugar uma vez por laço."""
    rng = np.random.default_rng(12)
    lista = []
    for _ in range(62):
        o, az = orbita(rng.uniform(.74, .965)), rng.uniform(0, tau)
        fase, tam, br = rng.uniform(), rng.uniform(.5, 1.25), rng.uniform(.25, 1)
        lista += [(o, az, fase + k / 3, tam, br) for k in range(3)]
    return lista


def mancha(tela, X, Y, sigma, luz):
    """Soma um ponto gaussiano de centro (X, Y), em pixels."""
    a = int(4 * sigma) + 2
    i, j = int(Y), int(X)
    y, x = np.mgrid[max(i - a, 0):min(i + a + 1, tela.shape[0]), max(j - a, 0):min(j + a + 1, tela.shape[1])]
    if y.size:
        tela[y, x] += np.exp(-((x - X) ** 2 + (y - Y) ** 2) / (2 * sigma ** 2))[..., None] * luz


def pinta_particulas(tela, t, lista):
    for o, az, fase, tam, br in lista:
        s = ((fase + t / 3) % 1) * 256
        i = int(s)
        rho, z = o[i] + (o[(i + 1) % 256] - o[i]) * (s - i)
        x, prof = rho * np.cos(az), rho * np.sin(az)
        # a superfície curva age como lente: o ponto parece mais longe do eixo
        lente = 1 / (1 - (1 - prof) * (N_AGUA - 1) / N_AGUA)
        x, y = x * lente, z * lente
        q = np.hypot(x, y)
        if q < .95:
            perto = .45 + .55 * (prof + 1) / 2
            mancha(tela, (CX + R * x) * ESC, (CY - R * y) * ESC, .95 * tam * perto * ESC / 2 + .35,
                   (CIANO * .6 + ESPUMA * .7) * br * perto * np.clip((.95 - q) / .12, 0, 1) * 1.5)


# Moléculas de CO2 no ar -----------------------------------------------------
def bola(tela, X, Y, r, tinta):
    """Esfera opaca com luz difusa e um brilho, em pixels."""
    a = int(r) + 2
    y, x = np.mgrid[int(Y) - a:int(Y) + a + 1, int(X) - a:int(X) + a + 1]
    ok = (y >= 0) & (y < tela.shape[0]) & (x >= 0) & (x < tela.shape[1])
    y, x = y[ok], x[ok]
    u, v = (x - X) / r, (y - Y) / r
    q = np.hypot(u, v)
    z = np.sqrt(np.clip(1 - q ** 2, 0, 1))
    dif = np.clip(-.5 * u - .6 * v + .62 * z, 0, 1)
    c = tinta * (.05 + .95 * dif[:, None] ** 1.4) + ESPUMA * .9 * (dif[:, None] ** 26)
    cob = np.clip((1 - q) * r + .5, 0, 1)[:, None]
    tela[y, x] = tela[y, x] * (1 - cob) + c * cob


# posição (unidades), escala, ângulo, fração do brilho; longe da gota e das bordas
CO2 = [(40, 62, 1.0, 25, 1), (62, 268, .72, -40, .75), (386, 74, .86, -28, .9), (398, 236, 1.05, 48, 1),
       (30, 170, .55, 70, .5), (412, 152, .50, 10, .5), (346, 306, .62, -12, .6), (118, 26, .48, -60, .45),
       (322, 24, .55, 35, .5), (112, 318, .42, 15, .4)]


def pinta_co2(tela, t):
    for i, (x, y, esc, ang, br) in enumerate(CO2):
        f = i * 2.4
        x += 5 * np.sin(tau * t + f) * esc
        y += 4 * np.sin(tau * t * (1 + i % 2) + 1.7 * f) * esc
        a = np.radians(ang + 16 * np.sin(tau * t + 2.1 * f))
        prof = .35 * np.sin(tau * t + f)                       # gira também em profundidade
        dx, dy = 11.5 * esc * np.cos(a) * np.cos(prof), 11.5 * esc * np.sin(a) * np.cos(prof)
        atomos = [(-1, 6.2, CIANO * .7 + GELO * .3), (0, 7.4, AZUL * .8 + ELETRICO * .1), (1, 6.2, CIANO * .7 + GELO * .3)]
        for s, r, tinta in sorted(atomos, key=lambda k: k[0] * np.sin(prof)):
            bola(tela, (x + s * dx) * ESC, (y + s * dy) * ESC, r * esc * ESC, tinta * br)


# respingos: gotas pequenas com a mesma óptica (x, y, raio)
RESPINGOS = [(74, 112, 8.5), (52, 214, 5), (96, 58, 4), (362, 128, 5.5), (368, 268, 9), (310, 58, 3.6),
             (346, 196, 3), (88, 292, 3.4), (22, 120, 3), (416, 298, 3.6)]


def fundo():
    """Noite com um clarão azul atrás da gota: é o que se vê através dela."""
    y, x = np.mgrid[0:ALT * ESC, 0:LARG * ESC] / ESC
    q = np.hypot((x - CX) / 1.15, y - CY) / R
    luz = np.exp(-np.clip(q - 1, 0, None) / .16)[..., None]
    return FUNDO + AZUL * .035 * luz


def quadro(i):
    t = i / QUADROS
    tela = fundo()
    pinta_co2(tela, t)
    for k, (cx, cy, r) in enumerate(RESPINGOS + [(CX, CY, R)]):
        grande = r == R
        if not grande:
            cy = cy + 2.5 * np.sin(tau * t + k)
        sub = SUB if grande else 6
        x0, y0 = int((cx - r) * ESC) - 1, int((cy - r) * ESC) - 1
        lado = int(2 * r * ESC) + 4
        g = (np.arange(lado * sub) + .5) / sub
        X, Y = np.meshgrid((x0 + g) / ESC - cx, cy - (y0 + g) / ESC)
        X, Y = X / r, Y / r
        dentro = X ** 2 + Y ** 2 < 1
        luz = np.zeros((*X.shape, 3))
        luz[dentro] = esfera(X[dentro], Y[dentro], t)
        media = lambda a: a.reshape(lado, sub, lado, sub, -1).mean((1, 3))
        luz, cob = media(luz), media(dentro.astype(float))
        a, b = max(y0, 0), max(x0, 0)
        corte = np.s_[a:min(y0 + lado, tela.shape[0]), b:min(x0 + lado, tela.shape[1])]
        dl = np.s_[a - y0:corte[0].stop - y0, b - x0:corte[1].stop - x0]
        tela[corte] = tela[corte] * (1 - cob[dl]) + luz[dl]
    pinta_particulas(tela, t, LISTA)

    img = 1 - np.exp(-1.35 * np.clip(tela, 0, None))
    img = (np.clip(img, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)
    return np.dstack([img, MOLDURA])


def moldura():
    k = 4
    im = Image.new("L", (LARG * ESC * k, ALT * ESC * k))
    ImageDraw.Draw(im).rounded_rectangle((0, 0, im.width - 1, im.height - 1), tema.RAIO * ESC * k, 255)
    return np.asarray(im.resize((LARG * ESC, ALT * ESC), Image.BOX))


LISTA, MOLDURA = particulas(), moldura()

if __name__ == "__main__":
    if sys.argv[1:2] == ["quadro"]:
        Image.fromarray(quadro(int(sys.argv[2]))).save(sys.argv[3])
    else:
        with Pool() as pool:
            filme = pool.map(quadro, range(QUADROS), chunksize=1)
            for nome, b in [("gota.webp", anima(filme, pool, 60, 85, exato=1)), ("gota-parada.webp", webp(filme[0], 90))]:
                (tema.ASSETS / nome).write_bytes(b)
                print(f"assets/{nome}  {len(b) / 1024:.0f} KB")
