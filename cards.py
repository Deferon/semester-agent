"""Учебные карточки в SVG, масштабируются без потери качества."""
from html import escape
from textwrap import wrap

def card(doc):
    rows = wrap(doc["text"],width=51)
    height = 190+53*len(rows)
    title = escape(f"Семестр   /   Тема {doc['topic']}   /   {doc['loc']}")
    lines = ''.join(f'<text x="72" y="{165+i*53}">{escape(t)}</text>' for i,t in enumerate(rows))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="{height}" viewBox="0 0 1280 {height}">'
            '<rect width="100%" height="100%" fill="#f3faf7"/>'
            '<g fill="#152f34" font-family="Arial, sans-serif" font-size="37">'
            f'<text x="72" y="82" fill="#006956" font-size="30">{title}</text>{lines}</g></svg>')
