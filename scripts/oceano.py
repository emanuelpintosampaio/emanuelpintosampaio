"""Banner do perfil: mar noturno em pontos de luz e uma gota absorvendo CO2.

Tudo sai de equação, e tudo fecha o loop de T segundos sem salto:
  mar      ondas de Gerstner com w = 2 pi m / T (m inteiro) e k = w^2 / g,
           ou seja, a relação de dispersão de águas profundas vale exatamente;
  respingo gotículas em queda livre, com o mesmo g das ondas;
  gota     difusão com reação numa esfera, série de sin(n pi r / a) / r, com
           contorno periódico; a superfície vibra nos modos de Rayleigh e a gota
           mostra o mar invertido pela lei de Snell (n = 1,333).

Uso: python scripts/oceano.py                    hero.webp, hero-parado.webp e fechamento.svg
     python scripts/oceano.py fechamento         só o fechamento
     python scripts/oceano.py quadro 12 x.png    só um quadro do banner, para teste
Precisa da libwebp 1.3 ou mais nova (libwebp.so.7), de latex e de dvisvgm.
"""
from __future__ import annotations

import ctypes as ct
import struct
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import tema

# Quadro: coordenadas de desenho em unidades de 900 x 360 ------------------
LARG, ALT = 900, 360
ESC = 16 / 9                     # pixels por unidade (1600 px de largura)
QUADROS, FPS = 90, 20
INICIO = 51                      # o loop abre no respingo; este é também o quadro parado
T = 3.4                          # segundos de mar em um loop (exibido em 4,5 s: câmera lenta)
G = 9.81

# Câmera: a H metros da água, olhando para o horizonte ---------------------
H, FOCO = 2.75, 470.0
XC, HORIZ = 450.0, 236.0
GOTA = dict(x=706.0, y=146.0, a=96.0, z=9.0)     # centro e raio na tela, profundidade

rng = np.random.default_rng(29)


def projeta(x, y, z):
    return XC + FOCO * x / z, HORIZ - FOCO * (y - H) / z


def desprojeta(X, Y, z):
    return (X - XC) * z / FOCO, H - (Y - HORIZ) * z / FOCO


CENTRO = np.array([*desprojeta(GOTA["x"], GOTA["y"], GOTA["z"]), GOTA["z"]])
LAMPADA = CENTRO + [0, 0, 5]     # um pouco atrás da gota, para a luz bater na face visível das ondas


# Mar ----------------------------------------------------------------------
FOCO_X, FOCO_Z, FOCO_T = 4.0, 13.0, .45 * T     # onde e quando as cristas se encontram


def espectro():
    """Ondas (kx, kz, w, amplitude, fase). m é o número de ciclos por loop.

    As fases são escolhidas para as cristas chegarem quase juntas em (FOCO_X, FOCO_Z):
    é a focalização que forma ondas gigantes, e é dela que sai o respingo.
    """
    ondas = []
    proa = np.radians(236)       # propagação média: vindo na direção da câmera, em diagonal
    for m, n, decl, abre in [(1, 4, .205, .30), (2, 6, .185, .55), (3, 7, .090, .8),
                             (4, 8, .050, 1.0), (5, 9, .032, 1.2)]:
        w = 2 * np.pi * m / T
        k = w * w / G
        for j in range(n):
            ang = proa + abre * rng.normal()
            kx, kz = k * np.cos(ang), k * np.sin(ang)
            amp = decl / k * rng.uniform(.6, 1.2) / np.sqrt(n / 2)
            fase = w * FOCO_T - kx * FOCO_X - kz * FOCO_Z + rng.normal() * (.35 + .25 * m)
            ondas.append((kx, kz, w, amp, fase))
    return np.array(ondas).T


ONDAS = espectro()


def mar(x, z, t, passo=0.0):
    """Superfície de Gerstner. Devolve posição e normal; `passo` filtra o que a malha não resolve."""
    X, Y, Z = x.copy(), np.zeros_like(x), z.copy()
    nx, ny, nz = np.zeros_like(x), np.ones_like(x), np.zeros_like(x)
    for kx, kz, w, a, f in ONDAS.T:
        k = np.hypot(kx, kz)
        A = a * np.exp(-(k * passo / 1.6) ** 2)
        th = kx * x + kz * z - w * t + f
        c, s = np.cos(th), np.sin(th)
        X -= A * kx / k * s
        Z -= A * kz / k * s
        Y += A * c
        nx += A * kx * s
        nz += A * kz * s
        ny -= A * k * c
    r = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    return X, Y, Z, nx / r, ny / r, nz / r


@lru_cache(None)
def malha():
    """Fileiras de pontos: finas perto do horizonte, abertas perto da câmera, convergindo sob a gota."""
    q = np.linspace(.06, 3.2, 205)[:, None]
    Yt = HORIZ + (ALT - HORIZ) * q ** 1.55
    z = FOCO * H / (Yt - HORIZ)
    dX = 2.1 + 3.3 * q
    j = np.arange(-560, 560)[None, :] + .5 * (np.arange(len(q)) % 2)[:, None]
    X = GOTA["x"] + j * dX
    return (X - XC) * z / FOCO, z * np.ones_like(X), dX * z / FOCO * np.ones_like(X)


# Pintura: tudo soma num campo escalar de luz, que o mapa ABISMO colore ----
class Tela:
    def __init__(self):
        self.w, self.h = round(LARG * ESC), round(ALT * ESC)
        self.luz = np.zeros((self.h, self.w), np.float64)

    def pontos(self, X, Y, r, I):
        """Discos com borda suavizada analiticamente (raio r em unidades)."""
        X, Y, r, I = (np.ravel(np.broadcast_to(v, np.broadcast(X, Y, r, I).shape))
                      for v in (X, Y, r, I))
        ok = (I > .004) & (X > -9) & (X < LARG + 9) & (Y > -9) & (Y < ALT + 9)
        X, Y, r, I = X[ok] * ESC, Y[ok] * ESC, r[ok] * ESC, I[ok]
        lado = np.ceil(r + .5).astype(int)
        for L in np.unique(lado):
            xs, ys, rs, Is = (v[lado == L][:, None] for v in (X, Y, r, I))
            dy, dx = (v.ravel()[None] for v in np.mgrid[-L:L + 1, -L:L + 1])
            px, py = np.floor(xs).astype(int) + dx, np.floor(ys).astype(int) + dy
            d = np.hypot(px + .5 - xs, py + .5 - ys)
            v = np.clip(rs + .5 - d, 0, 1) * np.minimum(1, (rs * 2) ** 2) * Is
            m = (v > 0) & (px >= 0) & (px < self.w) & (py >= 0) & (py < self.h)
            self.luz += np.bincount(py[m] * self.w + px[m], v[m],
                                    self.w * self.h).reshape(self.h, self.w)


def rgb(cor):
    return np.array([int(cor[p:p + 2], 16) for p in (1, 3, 5)], float)


PALETA = np.array([rgb(c) for c in tema.ABISMO])


def colore(luz):
    u = np.clip(luz, 0, 1) * (len(PALETA) - 1)
    return np.stack([np.interp(u, np.arange(len(PALETA)), PALETA[:, c]) for c in range(3)], -1)


def ilumina(X, Y, Z, nx, ny, nz):
    """A gota é a única fonte de luz: difusa + especular (Blinn), caindo com a distância."""
    lx, ly, lz = LAMPADA[0] - X, LAMPADA[1] - Y, LAMPADA[2] - Z
    d = np.sqrt(lx ** 2 + ly ** 2 + lz ** 2)
    vx, vy, vz = -X, H - Y, -Z
    dv = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    hx, hy, hz = lx / d + vx / dv, ly / d + vy / dv, lz / d + vz / dv
    hh = np.sqrt(hx ** 2 + hy ** 2 + hz ** 2)
    esp = np.clip((nx * hx + ny * hy + nz * hz) / hh, 0, 1) ** 60
    dif = np.clip((nx * lx + ny * ly + nz * lz) / d, 0, 1)
    queda = 1 / (1 + (d / 9.0) ** 2)
    crista = np.clip((Y + .25) / 1.5, 0, 1) ** 2
    return np.exp(-Z / 90) * (.15 + .60 * crista * (.20 + queda) + 1.1 * dif * queda
                              + .75 * esp * queda ** .5)


def pinta_mar(tela, t):
    x, z, passo = malha()
    X, Y, Z, nx, ny, nz = mar(x, z, t, passo)
    U, V = projeta(X, Y, Z)
    # Oclusão: de perto para longe, cada coluna guarda o ponto mais alto já visto.
    col = np.arange(0, LARG + 1, 1.5)
    linhas = np.array([np.interp(col, u, v) for u, v in zip(U, V)])[::-1]
    teto = np.minimum.accumulate(linhas, 0)[::-1]
    teto = np.vstack([teto[1:], np.full(len(col), 1e9)])
    lim = np.array([np.interp(u, col, h) for u, h in zip(U, teto)])
    visivel = np.clip((lim - V) / 1.0 + .6, 0, 1)

    I = ilumina(X, Y, Z, nx, ny, nz) * (.6 + .4 * np.clip((U - 60) / 480, 0, 1))
    dist = np.clip((V - HORIZ) / (ALT - HORIZ), 0, 1)
    tela.pontos(U, V, .5 + .75 * dist, np.clip(I, 0, 1.2) * visivel * (I > .03))


# Respingo: queda livre a partir das cristas -------------------------------
def lanca(n, instante, folga, centro, espalha, impulso, semente):
    """Gotículas arrancadas dos pontos mais altos de uma nuvem de candidatos em (x, z, t)."""
    r = np.random.default_rng(semente)
    N = n * 9
    t0 = instante + folga * r.uniform(-1, 1, N)
    x0 = centro[0] + r.normal(0, espalha, N)
    z0 = centro[1] + r.normal(0, .5 * espalha, N)
    X, Y, Z = mar(x0, z0, t0)[:3]
    alto = np.argsort(-Y)[:n]
    vy = impulso * r.weibull(1.7, n) + .6
    return np.array([X[alto], Y[alto], Z[alto], r.normal(-.3, .30, n) * vy, vy,
                     r.normal(-.5, .5, n), t0[alto],
                     r.uniform(.6, 1.1, n) + .5 * (r.random(n) < .1)])


GOTICULAS = np.hstack([
    lanca(150, FOCO_T, .5, (FOCO_X + .8, FOCO_Z), 2.6, 3.0, 5),
    lanca(90, 0, T / 2, (6, 15), 5.0, 2.0, 6)])


def pinta_respingo(tela, t):
    x0, y0, z0, vx, vy, vz, t0, raio = GOTICULAS
    for e in range(10):                                  # rastro estroboscópico: a parábola
        tau = (t - t0) % T - e * .025
        x, y, z = x0 + vx * tau, y0 + vy * tau - G * tau ** 2 / 2, z0 + vz * tau
        vivo = (tau > 0) & (tau < 2 * vy / G + .5) & (y > mar(x, z, t)[1] - .1)
        X, Y = projeta(x, y, z)
        vivo = vivo * np.where(Y < 222, np.clip((X - 508) / 20, 0, 1), 1)   # não toca no texto
        luz = np.clip(1.25 - np.hypot(X - GOTA["x"], Y - GOTA["y"]) / 330, .25, 1)
        tela.pontos(X, Y, raio * (1 if e == 0 else .5) * 14 / z,
                    luz * (1.0 if e == 0 else .62 * (1 - e / 10) ** 1.2) * vivo)


# Gota ---------------------------------------------------------------------
def concentracao(r, t, difus=.055, reacao=.5, modos=80):
    """c(r, t) na esfera de raio 1: c_t = D lap(c) - R c, com c(1, t) = g(t) periódico.

    c = g(t) + soma_n u_n(t) sin(n pi r) / r, e cada u_n obedece a uma EDO linear
    com forçamento periódico, resolvida exatamente.
    """
    n = np.arange(1, modos + 1)
    beta = 2 * (-1.0) ** (n + 1) / (n * np.pi)
    lam = difus * (n * np.pi) ** 2 + reacao
    c0, c1, w = .90, .10, 2 * np.pi / T
    onda = c1 * np.exp(1j * w * t)
    g = c0 + onda
    u = -beta * (reacao * c0 / lam + (reacao + 1j * w) * onda / (1j * w + lam))
    r = np.maximum(np.asarray(r, float), 1e-6)
    return np.real(g + np.tensordot(np.sin(np.pi * r[..., None] * n) / r[..., None], u, 1))


def raio_gota(cos, t):
    """Vibração de Rayleigh: w_l^2 ~ l(l-1)(l+2), logo w2 : w3 : w4 = 1 : 1,94 : 3.

    O 1,94 é arredondado para 2, para a vibração fechar junto com o loop.
    """
    p2 = (3 * cos ** 2 - 1) / 2
    p3 = (5 * cos ** 3 - 3 * cos) / 2
    p4 = (35 * cos ** 4 - 30 * cos ** 2 + 3) / 8
    f = 2 * np.pi * t / T
    return 1 + .030 * p2 * np.cos(f) + .014 * p3 * np.cos(2 * f + 1) + .009 * p4 * np.cos(3 * f + 2)


RAIOS = np.linspace(0, 1, 200)
EIXO = np.radians(24)            # inclinação do eixo da gota
B = np.linspace(0, 1, 400)       # parâmetro de impacto do raio que atravessa a gota
DESVIO = 2 * (np.arcsin(B) - np.arcsin(B / 1.333))      # Snell na entrada e na saída


def base_gota():
    a = (CENTRO - [0, H, 0]) / np.linalg.norm(CENTRO - [0, H, 0])
    d = np.cross([0, 1, 0], a)
    d /= np.linalg.norm(d)
    return a, d, np.cross(a, d)


@lru_cache(None)
def rede_refratada(p=.043):
    """Pontos do mar vistos por dentro da gota: rede hexagonal no disco, levada à água por Snell."""
    i, j = np.mgrid[-45:46, -45:46]
    u, v = (p * (i + .5 * (j % 2))).ravel(), (p * .866 * j).ravel()
    b = np.hypot(u, v) + 1e-9
    u, v, b = u[b < .985], v[b < .985], b[b < .985]
    a, d, c = base_gota()
    al = np.interp(b, B, DESVIO)[:, None]
    raio = np.cos(al) * a - np.sin(al) * ((u / b)[:, None] * d + (v / b)[:, None] * c)
    s = -CENTRO[1] / np.minimum(raio[:, 1], -1e-6)
    ok = (raio[:, 1] < 0) & (s < 150)
    P = CENTRO + s[ok, None] * raio[ok]
    return P[:, 0], P[:, 2], s[ok] * p * .5


def pinta_refracao(tela, t):
    """O mar invertido que uma gota de verdade mostra (lente esférica, n = 1,333)."""
    x, z, passo = rede_refratada()
    X, Y, Z, *n = mar(x, z, t, passo)
    D = np.stack([X, Y, Z], -1) - CENTRO
    a, d, c = base_gota()
    e1, e2 = D @ d, D @ c
    tr = np.hypot(e1, e2) + 1e-9
    b = np.interp(np.arctan2(tr, D @ a), DESVIO, B)
    co = (-e1 * np.sin(EIXO) - e2 * np.cos(EIXO)) / tr
    R = GOTA["a"] * b * raio_gota(co, t)
    olha = np.einsum("ij,ij->i", -D, np.stack(n, -1)) / np.linalg.norm(D, axis=1)
    I = np.clip(ilumina(X, Y, np.abs(Z), *n), 0, 1) * np.clip(olha * 12, 0, 1)
    tela.pontos(GOTA["x"] - R * e1 / tr, GOTA["y"] + R * e2 / tr, .5 + .42 * b, 1.1 * I)


def pinta_gota(tela, t):
    a, cx, cy = GOTA["a"], GOTA["x"], GOTA["y"]
    yy, xx = np.mgrid[:tela.h, :tela.w]
    dx, dy = (xx + .5) / ESC - cx, (yy + .5) / ESC - cy
    s = np.hypot(dx, dy) + 1e-9
    cos = (dx * np.sin(EIXO) - dy * np.cos(EIXO)) / s
    borda = a * raio_gota(cos, t)
    rho = s / borda
    dentro = np.clip((borda - s) * ESC + .5, 0, 1)
    tela.luz *= 1 - .93 * dentro                          # a água na frente tapa o mar

    c = np.interp(np.minimum(rho, 1), RAIOS, concentracao(RAIOS, t))
    tela.luz += dentro * .50 * c ** 1.7

    pinta_refracao(tela, t)
    face = (dx * -.5 - dy * .7) / s
    esp = .55 + 1.25 * face ** 4                          # a borda engrossa em duas luas opostas
    tela.luz += (.60 + .55 * face ** 2) * np.exp(-((s - borda + esp) / esp) ** 2)
    tela.luz += .20 * np.exp(-np.maximum(s - borda, 0) / 13) * (1 - dentro)


# CO2 ----------------------------------------------------------------------
def pinta_co2(tela, t, n=46):
    """Moléculas O-C-O puxadas por um sumidouro esférico; dentro da gota viram soluto.

    Fora, dr/dt ~ -1/r^2 (fluxo estacionário). Dentro, avanço difusivo ~ raiz do tempo.
    Cada molécula vive dois loops, por isso a metade nova entra no lugar da metade velha.
    """
    r = np.random.default_rng(11)
    ang, fase, gira = r.uniform(0, 2 * np.pi, n), r.uniform(0, 1, n), r.uniform(0, np.pi, n)
    r0, volta = r.uniform(1.65, 2.35, n), r.choice([-1, 1], n)
    perto, funda = r.uniform(.65, 1.15, n), r.uniform(.25, .6, n)
    for ciclo in (0, 1):
        s = (ciclo + (t / T + fase) % 1) / 2
        fora = np.clip(s / .62, 0, 1)
        dentro = np.clip((s - .62) / .38, 0, 1)
        R = np.where(s < .62, np.cbrt(r0 ** 3 - (r0 ** 3 - 1) * fora), 1 - funda * np.sqrt(dentro))
        th = ang + .16 * np.sin(2 * np.pi * (s + fase))
        X, Y = GOTA["x"] + GOTA["a"] * R * np.cos(th), GOTA["y"] - GOTA["a"] * R * np.sin(th)
        giro = gira + volta * 2 * np.pi * s
        ar = np.clip(s / .2, 0, 1) * np.clip((HORIZ - Y) / 10, 0, 1) * (s < .62) * perto
        for e, raio, luz in [(-1, 1.15, .85), (0, .85, .45), (1, 1.15, .85)]:
            tela.pontos(X + 2.9 * e * perto * np.cos(giro), Y + 2.9 * e * perto * np.sin(giro),
                        raio * perto, luz * ar)
        tela.pontos(X, Y, 1.0 * perto, .85 * (1 - dentro) ** 1.2 * (s >= .62))


# Texto --------------------------------------------------------------------
@lru_cache(None)
def letreiro():
    """Camadas (cobertura, cor) do texto, rasterizadas a 4x e reduzidas."""
    camadas = []
    for txt, x, y, tam, fonte, cor in [
            ("Emanuel", 42, 112, 74, "titulo", tema.TINTA),
            ("Pinto Sampaio", 42, 182, 74, "titulo", tema.TINTA)]:
        k = 4 * ESC
        im = Image.new("L", (round(LARG * ESC) * 4, round(ALT * ESC) * 4))
        f = ImageFont.truetype(str(tema.FONTES / tema._ARQ[fonte]), tam * k)
        ImageDraw.Draw(im).text((x * k, y * k), txt, 255, f, anchor="ls")
        cob = np.asarray(im.resize((im.width // 4, im.height // 4), Image.BOX), float) / 255
        camadas.append((cob[..., None], rgb(cor)))
    return camadas


# Banner -------------------------------------------------------------------
@lru_cache(None)
def cantos():
    """Transparência dos cantos arredondados, com borda suave."""
    w, h = round(LARG * ESC), round(ALT * ESC)
    im = Image.new("L", (w * 4, h * 4))
    ImageDraw.Draw(im).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), tema.RAIO * ESC * 4, fill=255)
    return np.asarray(im.resize((w, h), Image.BOX))


def quadro(i):
    """Quadro i do loop, RGBA."""
    t = T * (i + INICIO) / QUADROS
    tela = Tela()
    pinta_mar(tela, t)
    pinta_respingo(tela, t)
    pinta_gota(tela, t)
    pinta_co2(tela, t)
    im = colore(tela.luz)
    for cob, cor in letreiro():
        im += (cor - im) * cob
    return np.dstack([im.round().astype(np.uint8), cantos()])


def emenda(quadros):
    """Salto do último para o primeiro quadro, comparado com o salto entre vizinhos."""
    a = [q[..., :3].astype(float) for q in quadros]
    d = [np.abs(a[i] - a[i - 1]).mean() for i in range(len(a))]
    print(f"emenda do loop: último para primeiro {d[0]:.3f}; entre vizinhos, "
          f"média {np.mean(d[1:]):.3f} e máxima {np.max(d[1:]):.3f}")


# Fechamento: perfis empilhados da mesma física, com oclusão ---------------
ALT_F, FILEIRAS, CHAVES, DUR_F = 200, 22, 14, 9


def espectro_calmo():
    """Mar de fundo com m = 1 e 2 ciclos por loop: pela dispersão, o comprimento cai com m^2."""
    r = np.random.default_rng(12)
    k1 = 2 * np.pi / 300                                 # onda longa: 300 unidades da tela
    for m, n, amp in [(1, 9, 15), (2, 9, 5.5)]:
        for _ in range(n):
            ang = r.normal(0, .75)
            yield (k1 * m * m * np.cos(ang), k1 * m * m * np.sin(ang), m,
                   amp * r.uniform(.6, 1.2) / np.sqrt(n / 2), r.uniform(0, 2 * np.pi))


def fechamento():
    """SVG animado: cada perfil é um caminho que cobre os de trás; na frente a linha vira ponto."""
    ondas = list(espectro_calmo())
    x = np.linspace(66, 874, 46)
    h = x[1] - x[0]

    def perfil(q, z, fase, x):
        alt = sum(a * np.cos(kx * x + kz * z - m * fase + f) for kx, kz, m, a, f in ondas)
        env = np.exp(-(np.abs(x - 470) / 330) ** 2.6)
        return env * 9 * np.logaddexp(0, (alt + 7) / 9) * (1.4 - .5 * q)

    def caminho(q, z, base, fase):
        y = base - perfil(q, z, fase, x)
        dy = -(perfil(q, z, fase, x + .5) - perfil(q, z, fase, x - .5))
        P = np.round(10 * np.stack([x, y], -1)).astype(int)
        c2 = np.round(10 * np.stack([x - h / 3, y - dy * h / 3], -1)).astype(int)
        d = f"M-90 {P[0, 1]}L{P[0, 0]} {P[0, 1]}s"
        nums = np.hstack([c2[1:] - P[:-1], P[1:] - P[:-1]]).ravel()
        d += "".join(f"{v}" if v < 0 or k == 0 else f" {v}" for k, v in enumerate(nums))
        return d + f"L9090 {P[-1, 1]}V2200H-90z"

    defs, corpo = "", ""
    for j in range(FILEIRAS):
        q = j / (FILEIRAS - 1)
        base, z = 68 + 122 * q ** 1.15, -14.0 * j
        quadros = [caminho(q, z, base, 2 * np.pi * i / CHAVES) for i in range(CHAVES)]
        paradas = ""
        for alto in np.linspace(0, 1, 7):                # brilho só depende da altura do perfil
            luz = min((.28 + .10 * q + 1.0 * alto ** 1.4) * (1 - q ** 4), 1)
            paradas += f'<stop offset="{alto:.3f}" stop-color="{tema.abismo(luz)}"/>'
        defs += (f'<linearGradient id="g{j}" gradientUnits="userSpaceOnUse" x1="0" x2="0" '
                 f'y1="{base * 10:.0f}" y2="{(base - 48) * 10:.0f}">{paradas}</linearGradient>')
        solta = min(max((q - .42) / .3, 0), 1)
        cheio = 48 * (1 - solta) ** 1.5                  # comprimento do traço: de linha a ponto
        traco = f' stroke-dasharray="{cheio:.1f} {52 - cheio:.1f}"' if solta else ""
        corpo += (f'<path stroke="url(#g{j})" stroke-width="{11.5 + 4.5 * solta:.1f}"{traco} '
                  f'd="{quadros[0]}">'
                  f'<animate attributeName="d" dur="{DUR_F}s" repeatCount="indefinite" '
                  f'values="{";".join(quadros + quadros[:1])}"/></path>')
    for nome, x1, x2 in (("some-e", 30, 270), ("some-d", 885, 660)):
        defs += (f'<linearGradient id="{nome}" gradientUnits="userSpaceOnUse" '
                 f'x1="{x1}" x2="{x2}" y1="0" y2="0">'
                 f'<stop stop-color="{tema.FUNDO}"/><stop offset="1" stop-color="{tema.FUNDO}" '
                 f'stop-opacity="0"/></linearGradient>')
    corpo = (f'<g clip-path="url(#moldura)"><g transform="scale(.1)" fill="{tema.FUNDO}" '
             f'stroke-linecap="round">{corpo}</g>'
             f'<path fill="url(#some-e)" d="M1 14h270v172H1z"/>'
             f'<path fill="url(#some-d)" d="M660 14h239v172H660z"/></g>')
    corpo += (f'<rect x=".5" y=".5" width="{LARG - 1}" height="{ALT_F - 1}" rx="{tema.RAIO}" '
              f'fill="none" stroke="{tema.LINHA}"/>')
    tema.salvar("fechamento.svg", tema.svg(
        LARG, ALT_F, corpo, "Mar de fundo",
        "Perfis empilhados de uma superfície de ondas que se desfaz em pontos no preto.", defs=defs))


# Codificação --------------------------------------------------------------
# A libwebp é chamada direto por causa de use_sharp_yuv: sem ela, a subamostragem de
# cor do WebP acinzenta os pontos pequenos. O Pillow não expõe essa opção.
class Config(ct.Structure):
    _fields_ = [("lossless", ct.c_int), ("quality", ct.c_float)] + [(n, ct.c_int) for n in (
        "method image_hint target_size").split()] + [("target_PSNR", ct.c_float)] + [
        (n, ct.c_int) for n in (
            "segments sns_strength filter_strength filter_sharpness filter_type autofilter "
            "alpha_compression alpha_filtering alpha_quality passes show_compressed preprocessing "
            "partitions partition_limit emulate_jpeg_size thread_level low_memory near_lossless "
            "exact use_delta_palette use_sharp_yuv qmin qmax").split()]


class Picture(ct.Structure):
    _fields_ = [("use_argb", ct.c_int), ("colorspace", ct.c_int), ("width", ct.c_int),
                ("height", ct.c_int), ("yuv", ct.c_void_p * 3), ("strides", ct.c_int * 2),
                ("a", ct.c_void_p), ("a_stride", ct.c_int), ("p1", ct.c_uint32 * 2),
                ("argb", ct.c_void_p), ("argb_stride", ct.c_int), ("p2", ct.c_uint32 * 3),
                ("writer", ct.c_void_p), ("custom_ptr", ct.c_void_p), ("resto", ct.c_byte * 512)]


class Memoria(ct.Structure):
    _fields_ = [("mem", ct.c_void_p), ("size", ct.c_size_t), ("max", ct.c_size_t),
                ("p", ct.c_uint32)]


def webp(rgba, qualidade, sns=80, exato=0):
    """Um quadro RGBA em WebP com perdas (arquivo completo, em bytes)."""
    lib = ct.CDLL("libwebp.so.7")
    h, w = rgba.shape[:2]
    cfg, pic, mem = Config(), Picture(), Memoria()
    assert lib.WebPConfigInitInternal(ct.byref(cfg), 0, ct.c_float(qualidade), 0x020F)
    cfg.method, cfg.use_sharp_yuv, cfg.sns_strength, cfg.exact = 6, 1, sns, exato
    assert lib.WebPPictureInitInternal(ct.byref(pic), 0x020F)
    pic.use_argb, pic.width, pic.height = 1, w, h
    lib.WebPMemoryWriterInit(ct.byref(mem))
    pic.writer = ct.cast(lib.WebPMemoryWrite, ct.c_void_p)
    pic.custom_ptr = ct.addressof(mem)
    dados = np.ascontiguousarray(rgba)
    assert lib.WebPPictureImportRGBA(ct.byref(pic), dados.ctypes.data_as(ct.c_void_p), 4 * w)
    assert lib.WebPEncode(ct.byref(cfg), ct.byref(pic))
    saida = ct.string_at(mem.mem, mem.size)
    lib.WebPPictureFree(ct.byref(pic))
    lib.WebPMemoryWriterClear(ct.byref(mem))
    return saida


def bloco(nome, dados):
    return nome + struct.pack("<I", len(dados)) + dados + b"\0" * (len(dados) % 2)


def anima(quadros, pool, qualidade, primeira=60, exato=0):
    """WebP animado em loop infinito.

    Os blocos de 16 x 16 que nunca mudam (texto, céu, cantos) só existem no primeiro
    quadro, em qualidade maior; nos outros são transparentes. O texto não cintila.
    exato=1 guarda a cor sob a transparência: evita contornos em fundos que não são pretos.
    """
    h, w = quadros[0].shape[:2]
    minimo, maximo = np.minimum.reduce(quadros), np.maximum.reduce(quadros)
    muda = (minimo != maximo).any(-1)
    muda = np.pad(muda, ((0, -h % 16), (0, -w % 16)))
    muda = muda.reshape(muda.shape[0] // 16, 16, -1, 16).any((1, 3))
    muda = np.kron(muda, np.ones((16, 16), bool))[:h, :w] & (quadros[0][..., 3] == 255)
    resto = [np.dstack([q[..., :3] * (muda | bool(exato))[..., None], muda * np.uint8(255)])
             for q in quadros[1:]]
    arquivos = pool.starmap(webp, [(quadros[0], primeira)] + [(q, qualidade, 80, exato) for q in resto], 1)

    tamanho = (w - 1).to_bytes(3, "little") + (h - 1).to_bytes(3, "little")
    corpo = bloco(b"VP8X", bytes([0x12, 0, 0, 0]) + tamanho) + bloco(b"ANIM", bytes(6))
    for arq in arquivos:
        partes, p = b"", 12
        while p < len(arq):                              # copia ALPH e VP8, deixa VP8X de fora
            fim = p + 8 + (n := struct.unpack_from("<I", arq, p + 4)[0]) + n % 2
            partes += arq[p:fim] if arq[p:p + 4] != b"VP8X" else b""
            p = fim
        corpo += bloco(b"ANMF", bytes(6) + tamanho + (1000 // FPS).to_bytes(3, "little")
                       + b"\0" + partes)
    return b"RIFF" + struct.pack("<I", len(corpo) + 4) + b"WEBP" + corpo


if __name__ == "__main__":
    if sys.argv[1:2] == ["quadro"]:
        Image.fromarray(quadro(int(sys.argv[2]))).save(sys.argv[3])
    elif sys.argv[1:2] == ["fechamento"]:
        fechamento()
    else:
        fechamento()
        with Pool() as pool:
            banner = pool.map(quadro, range(QUADROS), chunksize=1)
            emenda(banner)
            for nome, b in [("hero.webp", anima(banner, pool, 34)),
                            ("hero-parado.webp", webp(banner[0], 92))]:
                (tema.ASSETS / nome).write_bytes(b)
                print(f"assets/{nome}  {len(b) / 1024:.0f} KB")
