"""Tema visual do perfil: paleta, tipografia e utilidades de SVG.

Todo texto vira contorno (path), porque o GitHub mostra SVG dentro de <img> e
bloqueia fontes externas. Assim o desenho sai igual em qualquer computador.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

RAIZ = Path(__file__).resolve().parent.parent
ASSETS = RAIZ / "assets"
FONTES = Path(__file__).resolve().parent / "fontes"

# Paleta: azul e preto. O #002AFF vem dos slides da defesa do TCC. ---------
FUNDO = "#04060C"      # fundo de todo painel
PAINEL = "#0A1020"     # superfície elevada (cards internos)
LINHA = "#1B2745"      # fios, eixos e bordas
TINTA = "#EEF6FF"      # texto principal
SUAVE = "#93A7C4"      # texto secundário
AZUL = "#002AFF"       # assinatura: SÓ brilho e preenchimento, nunca texto ou linha fina
ELETRICO = "#3F7BF0"   # linhas e formas
CIANO = "#33B5F5"      # linhas de dados e destaque
GELO = "#7FE0FF"       # valores e pontos mais quentes
ESPUMA = "#EEFAFF"     # o branco do brilho

ABISMO = ["#04060C", "#050E33", "#021A8C", "#002AFF", "#2A63F5",
          "#33B5F5", "#7FE0FF", "#EEFAFF"]

LARGURA = 900          # largura do viewBox de peças de largura inteira
MEIA = 440             # largura do viewBox de peças em par
RAIO = 14              # raio dos cantos

_ARQ = {
    "titulo": "lmroman17-regular.otf",    # nome e títulos grandes (>= 30)
    "sans": "lmsans10-regular.otf",       # rótulos pequenos
}


@lru_cache(maxsize=None)
def _fonte(nome: str):
    f = TTFont(FONTES / _ARQ[nome])
    return f, f.getGlyphSet(), f.getBestCmap(), f["head"].unitsPerEm


def largura(txt: str, tam: float, fonte: str = "sans", esp: float = 0) -> float:
    f, _, cmap, upm = _fonte(fonte)
    w = sum(f["hmtx"][cmap.get(ord(c), ".notdef")][0] for c in txt) * tam / upm
    return w + esp * max(len(txt) - 1, 0)


def texto(txt: str, x: float, y: float, tam: float, cor: str = TINTA,
          fonte: str = "sans", ancora: str = "start", esp: float = 0,
          extra: str = "") -> str:
    """Texto como <path>. (x, y) é a linha de base; ancora: start|middle|end."""
    f, gs, cmap, upm = _fonte(fonte)
    falta = [c for c in txt if ord(c) not in cmap]
    if falta:
        raise ValueError(f"fonte {fonte} não tem {falta!r}")
    w = largura(txt, tam, fonte, esp)
    cx = x - {"start": 0, "middle": w / 2, "end": w}[ancora]
    k = tam / upm
    pen = SVGPathPen(gs, ntos=lambda v: f"{v:.2f}".rstrip("0").rstrip("."))
    for c in txt:
        g = cmap[ord(c)]
        gs[g].draw(TransformPen(pen, (k, 0, 0, -k, cx, y)))
        cx += f["hmtx"][g][0] * k + esp
    return f'<path fill="{cor}" d="{pen.getCommands()}" {extra}/>'


def abismo(t: float) -> str:
    """Mapa de cores do perfil: do fundo (0) à espuma (1), passando pelo AZUL."""
    t = min(max(t, 0.0), 1.0) * (len(ABISMO) - 1)
    i = min(int(t), len(ABISMO) - 2)
    a, b = (tuple(int(ABISMO[j][p:p + 2], 16) for p in (1, 3, 5)) for j in (i, i + 1))
    return "#%02x%02x%02x" % tuple(round(p + (q - p) * (t - i)) for p, q in zip(a, b))


def svg(w: float, h: float, corpo: str, titulo: str, desc: str = "",
        estilo: str = "", defs: str = "", painel: bool = True) -> str:
    """Documento completo. painel=True desenha o fundo escuro arredondado."""
    fundo = (f'<rect x=".5" y=".5" width="{w - 1}" height="{h - 1}" rx="{RAIO}" '
             f'fill="{FUNDO}" stroke="{LINHA}"/>') if painel else ""
    recorte = f'<clipPath id="moldura"><rect width="{w}" height="{h}" rx="{RAIO}"/></clipPath>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
            f'height="{h}" role="img" aria-labelledby="t d"><title id="t">{titulo}</title>'
            f'<desc id="d">{desc}</desc><defs>{recorte}{defs}</defs>'
            f'<style>{estilo}@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}'
            f'</style>{fundo}{corpo}</svg>')


def salvar(nome: str, conteudo: str) -> Path:
    p = ASSETS / nome
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(conteudo, encoding="utf-8")
    print(f"{p.relative_to(RAIZ)}  {len(conteudo) / 1024:.0f} KB")
    return p
