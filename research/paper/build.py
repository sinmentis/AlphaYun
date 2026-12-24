#!/usr/bin/env python3
"""Turn manuscript.md into one self-contained manuscript.html: figures embedded, math as MathML, no scripts, no web requests.

Needs: pip install markdown latex2mathml.   Usage: python build.py   (reads and writes next to this file)
"""
import base64, html, re, sys
from pathlib import Path
from urllib.parse import unquote

import markdown
from latex2mathml.converter import convert

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "manuscript.md", HERE / "manuscript.html"
MIME = {".svg": "image/svg+xml", ".png": "image/png"}

CSS = """
:root{color-scheme:light;--ink:#1c1c1c;--soft:#5a5a5a;--line:#d9d9d9;--link:#1557a8}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:#fff;color:var(--ink);font:1.0625rem/1.62 Charter,"Iowan Old Style",Georgia,"Times New Roman",serif}
main{max-width:44rem;margin:0 auto;padding:2.5rem 1.25rem 5rem;overflow-wrap:break-word}
h1,h2,h3,figcaption,table,details,.note{font-family:system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
h1{font-size:clamp(1.55rem,5vw,2.1rem);line-height:1.22;margin:0 0 1rem;text-wrap:balance}
h2{font-size:1.32rem;line-height:1.3;margin:2.8rem 0 .7rem}
h3{font-size:1.06rem;margin:1.8rem 0 .5rem}
p,ul,ol{margin:0 0 1rem}
ul,ol{padding-left:1.4rem}
li{margin:.3rem 0}
a{color:var(--link)}
code{font:.86em ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;overflow-wrap:anywhere}
.abstract{border:solid var(--line);border-width:1px 0;padding:1.1rem 0 .3rem;margin:1.6rem 0}
.abstract h2{margin:0 0 .5rem;font-size:1.05rem}
.eq,.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
.eq{margin:0 0 1rem;padding:.35rem 0}
.eq math{font-size:1.06em}
math{font-family:"STIX Two Math","Cambria Math","Latin Modern Math",math}
.scroll{margin:1.3rem 0 .5rem}
table{border-collapse:collapse;width:100%;font-size:.9rem;line-height:1.42}
th,td{text-align:left;vertical-align:top;padding:.5rem .7rem .5rem 0;border-bottom:1px solid var(--line)}
thead th{border-bottom:1.5px solid var(--ink)}
.note{font-size:.88rem;line-height:1.5;color:var(--soft);margin-bottom:1.6rem}
.note em{font-style:normal}
figure{margin:2rem 0}
figure img{display:block;width:100%;height:auto}
figcaption{font-size:.88rem;line-height:1.52;color:var(--soft);margin-top:.7rem}
figcaption strong{color:var(--ink)}
details{margin:1.4rem 0;font-size:.92rem}
summary{cursor:pointer;padding:.4rem 0}
details ul{list-style:none;padding-left:0;margin:.3rem 0}
.refs{padding-left:0;list-style:none;font-size:.95rem;line-height:1.5}
.refs li{padding-left:1.4rem;text-indent:-1.4rem;margin:.5rem 0}
@media(max-width:640px){main{padding-top:1.5rem}figure .scroll img{width:36rem;max-width:none}th,td{min-width:6.2rem}}
@media print{main{max-width:none;padding:0}details{display:none}figure,table,.eq{break-inside:avoid}h2,h3{break-after:avoid}}
"""


def take_math(text):
    """Replace $$...$$ and $...$ by tokens that markdown leaves alone. Code spans are skipped."""
    found = []

    def keep(m):
        if m.group("code"):
            return m.group(0)
        tex = m.group("block") or m.group("inline")
        found.append((tex.strip(), m.group("block") is not None))
        return f"MATHTOKEN{len(found) - 1}END"

    pattern = r"(?P<code>`[^`\n]*`)|\$\$(?P<block>.+?)\$\$|(?<!\\)\$(?P<inline>[^$\n]+?)\$"
    return re.sub(pattern, keep, text, flags=re.S), found


def put_math(page, found):
    def one(m):
        tex, block = found[int(m.group(1))]
        ml = convert(tex, display="block" if block else "inline")
        # Spacing that the converter leaves out: "log s" needs a gap, "a/b" needs none.
        ml = re.sub(r"<mi>(log|clip)</mi>(?!<mo[^>]*>(?:\(|&#x00028;))", r'<mi>\1</mi><mspace width="0.17em"/>', ml)
        ml = ml.replace("</mi><mi>log</mi>", '</mi><mspace width="0.17em"/><mi>log</mi>')
        ml = re.sub(r"<mo>(?:/|&#x0002F;)</mo>", '<mo lspace="0.06em" rspace="0.06em">/</mo>', ml)
        if "\\" in re.sub(r"<[^>]+>", "", ml):
            sys.exit(f"formula not converted: {tex}")
        return f'<div class="eq" tabindex="0">{ml}</div>' if block else ml

    page = re.sub(r"<p>\s*(MATHTOKEN\d+END)\s*</p>",
                  lambda m: m.group(1) if found[int(m.group(1)[9:-3])][1] else m.group(0), page)
    return re.sub(r"MATHTOKEN(\d+)END", one, page)


def embed(path):
    f = HERE / unquote(path)
    return f"data:{MIME[f.suffix]};base64," + base64.b64encode(f.read_bytes()).decode()


def build():
    text, found = take_math(SRC.read_text(encoding="utf-8"))
    title = re.match(r"# (.+)", text).group(1)
    md = markdown.Markdown(extensions=["tables", "toc", "sane_lists"], output_format="html")
    page = md.convert(text)

    # An image followed by its caption paragraph becomes a figure.
    def figure(m):
        tag = m.group(1)
        src, alt = re.search(r'src="([^"]+)"', tag).group(1), re.search(r'alt="([^"]*)"', tag).group(1)
        return (f'<figure><div class="scroll"><img src="{embed(src)}" alt="{alt}"></div>'
                f"<figcaption>{m.group(2)}</figcaption></figure>")

    page = re.sub(r"<p>(<img [^>]+>)</p>\s*<p>(<strong>Figure .*?)</p>", figure, page, flags=re.S)
    if re.search(r'<img [^>]*src="(?!data:)', page):
        sys.exit("an image was not embedded; is its caption missing?")
    page = page.replace("<table>", '<div class="scroll" tabindex="0"><table>').replace("</table>", "</table></div>")
    page = re.sub(r"<p><em>(Table \d.*?)</p>", r'<p class="note"><em>\1</p>', page, flags=re.S)

    contents = "".join(f'<li><a href="#{t["id"]}">{t["name"]}</a></li>'
                       for t in md.toc_tokens[0]["children"] if t["name"] != "Abstract")
    page, n = re.subn(r'(<h2 id="abstract">.*?)(?=<h2 )',
                      lambda m: f'<section class="abstract">{m.group(1)}</section>'
                                f"<details><summary>Contents</summary><ul>{contents}</ul></details>", page, count=1, flags=re.S)
    head, refs = page.rsplit('<h2 id="references">', 1)
    page = head + '<h2 id="references">' + refs.replace("<ul>", '<ul class="refs">', 1)
    page = put_math(page, found)
    if n != 1 or "MATHTOKEN" in page:
        sys.exit("build failed: abstract not found or a formula was left over")

    OUT.write_text(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{CSS}</style>
</head>
<body><main>
{page}
</main></body>
</html>
""", encoding="utf-8")
    print(f"{OUT}: {OUT.stat().st_size / 1024:.0f} kB, {len(found)} formulas, {page.count('<figure>')} figures")


if __name__ == "__main__":
    build()
