#!/usr/bin/env python3
"""Generate a self-contained static documentation site for GPEvo.

Reads README.md / README.cn.md and every docs/*.md, converts them to HTML,
and writes a single offline-capable site/index.html with navigation,
bilingual switching, table of contents, search and theme toggle.
"""
from __future__ import annotations

import base64
import html
import json
import re
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "index.html"

# ---------------------------------------------------------------------------
# Math: a small, dependency-free LaTeX -> readable HTML transform
# ---------------------------------------------------------------------------
MATH_OPS = {
    r"\mu": "μ", r"\sigma": "σ", r"\phi": "φ", r"\Phi": "Φ", r"\rho": "ρ",
    r"\lambda": "λ", r"\theta": "θ", r"\alpha": "α", r"\beta": "β",
    r"\epsilon": "ε", r"\delta": "δ", r"\gamma": "γ", r"\pi": "π",
    r"\Gamma": "Γ", r"\Delta": "Δ", r"\Omega": "Ω", r"\infty": "∞",
    r"\int": "∫", r"\sum": "∑", r"\sim": "~", r"\to": "→",
    r"\Rightarrow": "⇒", r"\approx": "≈", r"\neq": "≠", r"\ge": "≥",
    r"\le": "≤", r"\cdot": "·", r"\times": "×", r"\pm": "±",
    r"\ldots": "…", r"\cdots": "…", r"\mathcal": "", r"\mathrm": "",
    r"\mathbf": "", r"\mathbb": "", r"\left": "", r"\right": "",
    r"\,": " ", r"\;": " ", r"\!": "", r"\quad": " ", r"\qquad": "  ",
}
MATH_FUNCS = {"max", "min", "exp", "log", "ln", "sin", "cos", "tan",
              "lim", "sup", "inf", "det", "arg", "sqrtx"}
ARG_CMDS = {"text", "mathrm", "mathcal", "mathbf", "mathbb", "operatorname", "sqrt"}


def _find_group(s: str, i: int) -> tuple[str, int]:
    """Return the contents of the {...} group starting at i, and the next index."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return s[i + 1:], len(s)


def _render_math(s: str) -> str:
    out: list[str] = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            j = i + 1
            while j < n and s[j].isalpha():
                j += 1
            cmd = s[i + 1:j]
            if not cmd:
                sym = s[j] if j < n else ""
                out.append(" " if sym in (",", ";", ":") else "")
                i = j + 1
                continue
            k = j
            while k < n and s[k].isspace():
                k += 1
            if cmd in ("frac", "dfrac", "tfrac") and k < n:
                if s[k] == "{":
                    a, k = _find_group(s, k)
                    while k < n and s[k].isspace():
                        k += 1
                else:
                    a = s[k]
                    k += 1
                if k < n:
                    while k < n and s[k].isspace():
                        k += 1
                    if s[k] == "{":
                        b, k = _find_group(s, k)
                    else:
                        b = s[k]
                        k += 1
                    out.append(f"({_render_math(a)})/({_render_math(b)})")
                    i = k
                    continue
            if cmd == "underbrace" and k < n:
                if s[k] == "{":
                    a, k = _find_group(s, k)
                else:
                    a, k = s[k], k + 1
                if k < n and s[k] == "_":
                    k += 1
                    if k < n and s[k] == "{":
                        _, k = _find_group(s, k)
                    elif k < n:
                        k += 1
                out.append(_render_math(a))
                i = k
                continue
            if cmd in ARG_CMDS and k < n:
                if s[k] == "{":
                    a, k = _find_group(s, k)
                else:
                    a, k = s[k], k + 1
                if cmd == "sqrt":
                    out.append("√" + _render_math(a))
                else:
                    out.append(_render_math(a))
                i = k
                continue
            key = "\\" + cmd
            if key in MATH_OPS:
                out.append(MATH_OPS[key])
            elif cmd in MATH_FUNCS:
                out.append(cmd)
            i = j
            continue
        if c in "_^":
            k = i + 1
            if k < n and s[k] == "{":
                a, k = _find_group(s, k)
                tag = "sub" if c == "_" else "sup"
                out.append(f"<{tag}>{_render_math(a)}</{tag}>")
                i = k
                continue
            if k < n:
                tag = "sub" if c == "_" else "sup"
                out.append(f"<{tag}>{html.escape(s[k])}</{tag}>")
                i = k + 1
                continue
        if c == "{":
            a, k = _find_group(s, i)
            out.append(_render_math(a))
            i = k
            continue
        if c == "}":
            i += 1
            continue
        out.append(html.escape(c))
        i += 1
    return "".join(out)


def pretty_math(raw: str) -> str:
    raw = raw.replace(r"\frac1\sigma", r"\frac{1}{\sigma}")
    return _render_math(raw).strip()


# ---------------------------------------------------------------------------
# Embedded assets (so the page works offline from file://)
# ---------------------------------------------------------------------------
def data_uri(path: Path) -> str:
    raw = path.read_bytes()
    mime = "image/svg+xml" if path.suffix.lower() == ".svg" else "image/png"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


ASSET_DATA = {}
for asset in (ROOT / "docs" / "assets").glob("*"):
    if asset.is_file() and asset.suffix.lower() in (".svg", ".png", ".jpg"):
        ASSET_DATA[asset.name] = data_uri(asset)


# ---------------------------------------------------------------------------
# Inline markup
# ---------------------------------------------------------------------------
def esc(s: str) -> str:
    return html.escape(s, quote=False)


def slugify(text: str) -> str:
    s = re.sub(r"<[^>]+>", "", text).lower()
    s = re.sub(r"[^\w\u4e00-\u9fff\-]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s or "section"


def render_image(alt: str, src: str) -> str:
    base = src.split("/")[-1].split("#")[0]
    if base in ASSET_DATA:
        return f'<img class="doc-img" src="{ASSET_DATA[base]}" alt="{esc(alt)}">'
    if src.startswith("http"):
        return f'<img class="doc-img" src="{esc(src)}" alt="{esc(alt)}">'
    if base.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp")):
        return f'<span class="asset-missing">[图片缺失: {esc(alt)}]</span>'
    return f'<code class="file-ref">{esc(alt)}</code>'


def render_link(label: str, url: str, page_id: str) -> str:
    if url.startswith("#"):
        anchor = urllib.parse.quote(url[1:])
        return f'<a class="anchor-link" href="#page={page_id}&amp;h={anchor}">{label}</a>'
    if url.startswith("http"):
        return f'<a href="{esc(url)}" target="_blank" rel="noopener">{label}</a>'
    base = url.split("/")[-1]
    if base in ("README.md", "README.cn.md"):
        return f'<a class="doc-link" href="#page=readme">{label}</a>'
    if base.endswith(".md"):
        target = base[:-3]
        if target not in PAGE_IDS:
            target = page_id
        return f'<a class="doc-link" href="#page={target}">{label}</a>'
    return f'<code class="file-ref">{label}</code>'


def inline(text: str, page_id: str) -> str:
    stash: dict[str, str] = {}

    def put(fragment: str) -> str:
        key = f"\x00P{len(stash)}\x00"
        stash[key] = fragment
        return key

    text = re.sub(r"`([^`\n]+)`",
                  lambda m: put(f'<code class="inline-code">{esc(m.group(1))}</code>'),
                  text)
    text = re.sub(r"(?<!\$)\$([^$\n]+?)\$(?!\$)",
                  lambda m: put(f'<span class="math-inline">{pretty_math(m.group(1))}</span>'),
                  text)
    text = re.sub(r"\\\((.+?)\\\)",
                  lambda m: put(f'<span class="math-inline">{pretty_math(m.group(1))}</span>'),
                  text)

    text = esc(text)

    text = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)",
                  lambda m: put(render_image(m.group(1), m.group(2))), text)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)",
                  lambda m: put(render_link(m.group(1), m.group(2), page_id)), text)
    text = re.sub(r"&lt;(https?://[^&]+)&gt;",
                  lambda m: f'<a href="{m.group(1)}" target="_blank" rel="noopener">{m.group(1)}</a>',
                  text)

    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"__(.+?)__", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![*\w])\*([^*\n]+?)\*(?![*\w])", r"<em>\1</em>", text)
    text = re.sub(r"(?<!\w)_([^_\n]+?)_(?!\w)", r"<em>\1</em>", text)
    text = re.sub(r"~~(.+?)~~", r"<del>\1</del>", text)

    for key, fragment in stash.items():
        text = text.replace(key, fragment)
    return text


# ---------------------------------------------------------------------------
# Block markup
# ---------------------------------------------------------------------------
LIST_RE = re.compile(r"^(\s*)([-*+]|\d+\.)\s+(.*)$")


def code_block_html(code: str, lang: str) -> str:
    label = "mermaid 图源" if lang == "mermaid" else (lang or "code")
    copy = "复制" if GLOBAL_LANG == "zh" else "Copy"
    return (
        '<div class="code-block"><div class="code-head">'
        f'<span class="code-lang">{esc(label)}</span>'
        f'<button class="copy-btn" type="button">{copy}</button></div>'
        f'<pre><code class="language-{esc(lang)}">{esc(code)}</code></pre></div>'
    )


def split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def parse_table(lines: list[str], i: int, page_id: str) -> tuple[str, int]:
    header = split_row(lines[i])
    delim = split_row(lines[i + 1])
    i += 2
    aligns = []
    for d in delim:
        if d.startswith(":") and d.endswith(":"):
            aligns.append("center")
        elif d.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    out = ['<div class="table-wrap"><table class="md-table"><thead><tr>']
    for c, a in zip(header, aligns):
        out.append(f'<th style="text-align:{a}">{inline(c, page_id)}</th>')
    out.append("</tr></thead><tbody>")
    while i < len(lines) and lines[i].strip().startswith("|"):
        cells = split_row(lines[i])
        i += 1
        out.append("<tr>")
        for idx, c in enumerate(cells):
            a = aligns[idx] if idx < len(aligns) else "left"
            out.append(f'<td style="text-align:{a}">{inline(c, page_id)}</td>')
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out), i


def parse_list(lines: list[str], i: int, page_id: str) -> tuple[str, int]:
    m = LIST_RE.match(lines[i])
    base = len(m.group(1).expandtabs(4))
    ordered = bool(re.match(r"\d+\.", m.group(2)))
    items: list[str] = []
    while i < len(lines):
        m = LIST_RE.match(lines[i])
        if not m:
            break
        ind = len(m.group(1).expandtabs(4))
        if ind != base:
            break
        marker = m.group(2)
        if bool(re.match(r"\d+\.", marker)) != ordered:
            break
        content = m.group(3)
        content_col = ind + len(marker) + 1
        i += 1
        cont: list[str] = []
        while i < len(lines):
            nl = lines[i]
            if not nl.strip():
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines) and (len(lines[j]) - len(lines[j].lstrip())) > base:
                    cont.append("")
                    i += 1
                    continue
                break
            ni = len(nl) - len(nl.lstrip())
            if ni > base:
                cont.append(nl[min(ni, content_col):])
                i += 1
            else:
                break
        inner = content + "\n" + "\n".join(cont)
        item_html = md_to_html(inner, page_id)
        if (item_html.count('<p class="md-p">') == 1 and item_html.endswith("</p>")):
            item_html = item_html[len('<p class="md-p">'):-len("</p>")]
        items.append(item_html)
    tag = "ol" if ordered else "ul"
    body = "".join(f"<li>{it}</li>" for it in items)
    return f'<{tag} class="md-list">{body}</{tag}>', i


def md_to_html(md: str, page_id: str) -> str:
    lines = md.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    ids: dict[str, int] = {}
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        m = re.match(r"^(\s*)(`{3,}|~{3,})\s*([\w+-]*)\s*$", line)
        if m:
            fence, width, lang = m.group(2)[0], len(m.group(2)), m.group(3)
            i += 1
            buf: list[str] = []
            while i < n:
                if re.match(r"^\s*" + re.escape(fence) + "{" + str(width) + r",}\s*$", lines[i]):
                    i += 1
                    break
                buf.append(lines[i])
                i += 1
            out.append(code_block_html("\n".join(buf), lang))
            continue

        if stripped.startswith("$$") or stripped.startswith("\\["):
            close = "$$" if stripped.startswith("$$") else "\\]"
            open_len = 2
            buf = []
            rest = stripped[open_len:].strip()
            if rest:
                buf.append(rest)
            i += 1
            while i < n and close not in lines[i]:
                buf.append(lines[i])
                i += 1
            if i < n:
                tail = lines[i].split(close)[0].strip()
                if tail:
                    buf.append(tail)
                i += 1
            out.append(f'<div class="math-block">{pretty_math(chr(10).join(buf))}</div>')
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            text = re.sub(r"\s+#+\s*$", "", m.group(2).strip())
            plain = re.sub(r"[*_`\[\]()]", "", text)
            slug = slugify(plain)
            cnt = ids.get(slug, 0)
            ids[slug] = cnt + 1
            if cnt:
                slug = f"{slug}-{cnt + 1}"
            out.append(
                f'<h{level} id="{slug}" class="md-heading">{inline(text, page_id)}'
                f'<a class="heading-anchor" href="#page={page_id}&amp;h={slug}">#</a></h{level}>'
            )
            i += 1
            continue

        if re.match(r"^(\*\s*){3,}$|^(-\s*){3,}$|^(_[ ]*){3,}$", stripped):
            out.append('<hr class="md-hr">')
            i += 1
            continue

        if "|" in stripped and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]):
            tbl, i = parse_table(lines, i, page_id)
            out.append(tbl)
            continue

        if stripped.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            out.append(f'<blockquote class="md-quote">{md_to_html(chr(10).join(buf), page_id)}</blockquote>')
            continue

        if LIST_RE.match(line):
            lst, i = parse_list(lines, i, page_id)
            out.append(lst)
            continue

        buf = [stripped]
        i += 1
        while i < n:
            nl = lines[i]
            if not nl.strip():
                break
            if re.match(r"^\s*(#{1,6}\s|>|```|~~~|\$\$)", nl):
                break
            if "|" in nl and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]):
                break
            if LIST_RE.match(nl):
                break
            buf.append(nl.strip())
            i += 1
        parts = []
        for idx, l in enumerate(buf):
            if idx:
                parts.append(" ")
            if l.endswith("  "):
                parts.append(inline(l[:-2].strip(), page_id) + "<br>")
            else:
                parts.append(inline(l, page_id))
        out.append(f'<p class="md-p">{"".join(parts)}</p>')
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Page definitions
# ---------------------------------------------------------------------------
DOC_META = [
    # id, group, zh label, en label, primary language
    ("ea_flowchart", "ea", "标准进化算法 (EA) 流程图", "EA Flowchart", "zh"),
    ("rotation_operator", "ea", "旋转算子默认行为", "Rotation Operator", "zh"),
    ("strain_matrix", "ea", "晶格应变与谱系字段", "Strain Matrix", "zh"),
    ("swarm_operator", "ea", "swarm 算子原理与适用性", "Swarm Operator", "zh"),
    ("swarm_pso_coefficients", "ea", "swarm PSO 系数推导", "Swarm PSO Coefficients", "zh"),
    ("fingerprint_method", "ea", "结构指纹方法", "Fingerprint Method", "en"),
    ("uq_active_learning", "gp", "GP 主动学习流程", "UQ Active Learning", "zh"),
    ("uq_active_learning_flowchart", "gp", "主动学习流程图", "UQ AL Flowchart", "zh"),
    ("expected_improvement", "gp", "高斯过程 EI 选择原理", "Expected Improvement", "zh"),
    ("ei_theoretical_basis", "gp", "EI 采集函数的理论依据", "EI Theoretical Basis", "zh"),
    ("feature_ablation", "gp", "特征消融实验", "Feature Ablation", "zh"),
    ("nn_residual_table", "gp", "近邻残差表", "NN Residual Table", "en"),
    ("rl_bandit_design", "rl", "算子级强化学习引入方案", "RL Bandit Design", "zh"),
    ("rl_bandit_tutorial", "rl", "强化学习模块教程", "RL Bandit Tutorial", "zh"),
    ("algorithm_review", "review", "全盘审查与改进建议", "Algorithm Review", "zh"),
    ("molecule_damage_check", "review", "分子损坏检测", "Molecule Damage Check", "zh"),
]

GROUPS = [
    {"id": "start", "zh": "快速开始", "en": "Getting started"},
    {"id": "ea", "zh": "进化算法与算子", "en": "Evolutionary algorithm"},
    {"id": "gp", "zh": "高斯过程与主动学习", "en": "GP & active learning"},
    {"id": "rl", "zh": "强化学习", "en": "Reinforcement learning"},
    {"id": "review", "zh": "审查与检测", "en": "Review & checks"},
]

PAGE_IDS = {"readme"} | {d[0] for d in DOC_META}
GLOBAL_LANG = "zh"


def collect_pages() -> list[dict]:
    pages = [{
        "id": "readme",
        "group": "start",
        "langs": ["en", "zh"],
        "title": {"zh": "README / 项目说明", "en": "README / Project guide"},
        "content": {
            "en": md_to_html((ROOT / "README.md").read_text(encoding="utf-8"), "readme"),
            "zh": md_to_html((ROOT / "README.cn.md").read_text(encoding="utf-8"), "readme"),
        },
    }]
    for doc_id, group, zh, en, lang in DOC_META:
        md = (ROOT / "docs" / f"{doc_id}.md").read_text(encoding="utf-8")
        pages.append({
            "id": doc_id,
            "group": group,
            "langs": [lang],
            "title": {"zh": zh, "en": en},
            "content": {lang: md_to_html(md, doc_id)},
        })
    return pages


# ---------------------------------------------------------------------------
# HTML shell
# ---------------------------------------------------------------------------
SHELL = r"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPEvo 文档 / Documentation</title>
<style>
:root{
  --bg:#ffffff;--panel:#f8f9fb;--panel-2:#eef1f6;--text:#1f2329;--muted:#667085;
  --border:#e4e7ec;--accent:#2563eb;--accent-soft:#dbeafe;--code-bg:#f2f4f7;
  --quote-bg:#f8fafc;--shadow:0 1px 3px rgba(16,24,40,.08);
  --font:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;
  --mono:"SFMono-Regular",Consolas,"Liberation Mono",Menlo,monospace;
}
html[data-theme="dark"]{
  --bg:#0f1115;--panel:#171a21;--panel-2:#1f2430;--text:#e5e7eb;--muted:#98a2b3;
  --border:#2b303c;--accent:#60a5fa;--accent-soft:#1e3a5f;--code-bg:#1b1f29;
  --quote-bg:#151a23;--shadow:0 1px 3px rgba(0,0,0,.45);
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;font-family:var(--font);font-size:15px;line-height:1.75;color:var(--text);background:var(--bg)}
button,input{font-family:inherit}
.app{display:flex;height:100vh;overflow:hidden}

/* sidebar */
.sidebar{width:286px;flex:0 0 286px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column}
.brand{padding:18px 18px 14px;border-bottom:1px solid var(--border)}
.brand-title{font-size:17px;font-weight:700;letter-spacing:.2px}
.brand-sub{font-size:12px;color:var(--muted);margin-top:2px}
.search-wrap{padding:12px 14px 6px}
.search{width:100%;padding:8px 11px;border:1px solid var(--border);border-radius:8px;background:var(--bg);color:var(--text);outline:none;font-size:13px}
.search:focus{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
.nav{flex:1;overflow-y:auto;padding:8px 10px 24px}
.nav-group{margin-top:14px}
.nav-group-title{font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);padding:6px 10px}
.nav-item{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:7px 10px;border-radius:7px;color:var(--text);text-decoration:none;font-size:13.5px;line-height:1.4}
.nav-item:hover{background:var(--panel-2)}
.nav-item.active{background:var(--accent-soft);color:var(--accent);font-weight:600}
.badge{font-size:10px;color:var(--muted);border:1px solid var(--border);border-radius:5px;padding:0 5px;white-space:nowrap;background:var(--bg)}
.nav-empty{padding:10px;color:var(--muted);font-size:13px}

/* main */
.main{flex:1;display:flex;flex-direction:column;min-width:0}
.topbar{height:56px;flex:0 0 56px;display:flex;align-items:center;gap:12px;padding:0 24px;border-bottom:1px solid var(--border);background:var(--bg)}
.crumb{font-size:13px;color:var(--muted);min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.crumb strong{color:var(--text);font-weight:600}
.spacer{flex:1}
.seg{display:flex;border:1px solid var(--border);border-radius:8px;overflow:hidden}
.seg button{border:0;background:var(--bg);color:var(--muted);padding:5px 11px;font-size:12px;cursor:pointer}
.seg button.on{background:var(--accent);color:#fff}
.icon-btn{border:1px solid var(--border);background:var(--bg);color:var(--text);border-radius:8px;padding:5px 10px;font-size:12px;cursor:pointer}
.icon-btn:hover{background:var(--panel-2)}
.body-wrap{flex:1;display:flex;min-height:0}
.scroller{flex:1;overflow-y:auto;padding:34px 46px 90px;scroll-behavior:smooth}
.article{max-width:920px;margin:0 auto}
.toc{width:228px;flex:0 0 228px;border-left:1px solid var(--border);padding:34px 16px 40px;overflow-y:auto;font-size:12.5px}
.toc-title{font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.07em;font-size:11px;margin-bottom:10px}
.toc-item{display:block;color:var(--muted);text-decoration:none;padding:4px 8px;border-left:2px solid transparent;line-height:1.45}
.toc-item:hover{color:var(--accent)}
.toc-item.h3{padding-left:18px}
.toc-item.active{color:var(--accent);border-left-color:var(--accent);background:var(--accent-soft)}

/* markdown */
.md-heading{line-height:1.35;scroll-margin-top:18px;position:relative}
h1.md-heading{font-size:27px;margin:6px 0 20px;padding-bottom:12px;border-bottom:1px solid var(--border)}
h2.md-heading{font-size:22px;margin:38px 0 14px;padding-bottom:8px;border-bottom:1px solid var(--border)}
h3.md-heading{font-size:17px;margin:26px 0 10px}
h4.md-heading{font-size:15px;margin:20px 0 8px}
.heading-anchor{opacity:0;color:var(--accent);text-decoration:none;margin-left:8px;font-weight:400}
.md-heading:hover .heading-anchor{opacity:.7}
.md-p{margin:12px 0}
.md-list{margin:12px 0;padding-left:24px}
.md-list li{margin:5px 0}
.md-list .md-list{margin:5px 0}
.md-quote{margin:18px 0;padding:10px 16px;background:var(--quote-bg);border-left:3px solid var(--accent);border-radius:0 8px 8px 0;color:var(--muted)}
.md-quote .md-p{margin:6px 0}
.md-hr{border:0;border-top:1px solid var(--border);margin:30px 0}
strong{font-weight:650}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
.inline-code{font-family:var(--mono);font-size:.88em;background:var(--code-bg);border:1px solid var(--border);border-radius:5px;padding:1px 5px;white-space:nowrap}
.file-ref{font-family:var(--mono);font-size:.85em;color:var(--muted);background:var(--code-bg);border-radius:4px;padding:1px 5px}
.math-inline{font-family:var(--mono);font-size:.9em;color:var(--text)}
.math-block{font-family:var(--mono);background:var(--code-bg);border:1px solid var(--border);border-radius:8px;padding:14px 18px;margin:18px 0;overflow-x:auto;white-space:pre-wrap;text-align:center;font-size:14px}
.math-block sub,.math-block sup{font-size:.72em}
.doc-img{max-width:100%;border:1px solid var(--border);border-radius:10px;margin:16px 0;background:#fff}
.asset-missing{display:inline-block;padding:6px 10px;border:1px dashed var(--border);border-radius:6px;color:var(--muted);font-size:13px;margin:8px 0}
.code-block{border:1px solid var(--border);border-radius:9px;overflow:hidden;margin:18px 0;background:var(--code-bg)}
.code-head{display:flex;align-items:center;justify-content:space-between;padding:6px 12px;background:var(--panel-2);border-bottom:1px solid var(--border);font-size:11px;color:var(--muted)}
.code-lang{font-family:var(--mono);text-transform:uppercase;letter-spacing:.05em}
.copy-btn{border:1px solid var(--border);background:var(--bg);color:var(--muted);border-radius:5px;padding:2px 9px;font-size:11px;cursor:pointer}
.copy-btn:hover{color:var(--accent);border-color:var(--accent)}
.code-block pre{margin:0;padding:14px 16px;overflow-x:auto;font-size:13px;line-height:1.6}
.code-block code{font-family:var(--mono);white-space:pre}
.table-wrap{overflow-x:auto;margin:18px 0}
.md-table{border-collapse:collapse;width:100%;font-size:13.5px}
.md-table th,.md-table td{border:1px solid var(--border);padding:8px 12px;vertical-align:top}
.md-table th{background:var(--panel-2);font-weight:650}
.md-table tr:nth-child(even) td{background:color-mix(in srgb,var(--panel) 60%,transparent)}
.lang-notice{background:var(--accent-soft);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:10px 14px;margin-bottom:20px;font-size:13px}
.site-footer{max-width:920px;margin:48px auto 0;padding-top:20px;border-top:1px solid var(--border);color:var(--muted);font-size:12px;text-align:center}
.site-footer a{color:var(--muted);text-decoration:none}
.site-footer a:hover{color:var(--accent);text-decoration:underline}
@media(max-width:1100px){.toc{display:none}}
@media(max-width:760px){
  .sidebar{position:fixed;z-index:20;height:100%;transform:translateX(-100%);transition:transform .2s;box-shadow:var(--shadow)}
  .sidebar.open{transform:none}
  .scroller{padding:24px 18px 70px}
  .menu-btn{display:inline-block}
}
.menu-btn{display:none}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar" id="sidebar">
    <div class="brand">
      <div class="brand-title">GPEvo</div>
      <div class="brand-sub" data-zh="分子晶体结构预测 · 文档中心" data-en="Molecular crystal prediction · Docs">分子晶体结构预测 · 文档中心</div>
    </div>
    <div class="search-wrap"><input id="search" class="search" type="search" placeholder="搜索文档 / Search docs"></div>
    <nav class="nav" id="nav"></nav>
  </aside>
  <div class="main">
    <header class="topbar">
      <button class="icon-btn menu-btn" id="menuBtn" type="button" data-zh="菜单" data-en="Menu">菜单</button>
      <div class="crumb" id="crumb"></div>
      <div class="spacer"></div>
      <div class="seg" id="langSeg">
        <button type="button" data-lang="en">EN</button>
        <button type="button" data-lang="zh">中文</button>
      </div>
      <button class="icon-btn" id="themeBtn" type="button">Dark</button>
    </header>
    <div class="body-wrap">
      <div class="scroller" id="scroller">
        <article class="article" id="article"></article>
        <footer class="site-footer">
          <a href="https://beian.miit.gov.cn/" target="_blank" rel="noopener">鲁ICP备2024111067号</a>
        </footer>
      </div>
      <aside class="toc" id="toc"></aside>
    </div>
  </div>
</div>
<script type="application/json" id="site-data">__DATA__</script>
<script>
(function(){
  const DATA = JSON.parse(document.getElementById('site-data').textContent);
  const pageMap = Object.fromEntries(DATA.pages.map(p => [p.id, p]));
  const groupMap = Object.fromEntries(DATA.groups.map(g => [g.id, g]));
  const state = {
    page: 'readme',
    lang: localStorage.getItem('gpevo-lang') || 'zh',
    query: ''
  };

  function readHash(){
    const raw = decodeURIComponent(location.hash.replace(/^#/, ''));
    const params = new URLSearchParams(raw);
    return { page: params.get('page') || 'readme', anchor: params.get('h') || '' };
  }
  function go(id, anchor){
    location.hash = '#page=' + encodeURIComponent(id) + (anchor ? '&h=' + encodeURIComponent(anchor) : '');
  }
  function setTheme(t){
    document.documentElement.setAttribute('data-theme', t);
    document.getElementById('themeBtn').textContent = t === 'dark' ? 'Light' : 'Dark';
    localStorage.setItem('gpevo-theme', t);
  }
  function applyChrome(){
    document.querySelectorAll('[data-zh]').forEach(el => {
      el.textContent = el.getAttribute(state.lang === 'zh' ? 'data-zh' : 'data-en') || el.textContent;
    });
    const seg = document.querySelectorAll('#langSeg button');
    seg.forEach(b => b.classList.toggle('on', b.dataset.lang === state.lang));
    document.getElementById('search').placeholder = state.lang === 'zh' ? '搜索文档 / Search docs' : 'Search docs / 搜索文档';
    document.querySelectorAll('.copy-btn').forEach(b => b.textContent = state.lang === 'zh' ? '复制' : 'Copy');
  }
  function renderNav(){
    const q = state.query.toLowerCase();
    const html = DATA.groups.map(g => {
      const items = DATA.pages.filter(p => p.group === g.id && (
        !q || p.title.zh.toLowerCase().includes(q) || p.title.en.toLowerCase().includes(q) || p.id.includes(q)
      ));
      if (!items.length) return '';
      const links = items.map(p => {
        const active = p.id === state.page ? ' active' : '';
        let badge = '<span class="badge">EN/中</span>';
        if (p.langs.length === 1) badge = '<span class="badge">' + (p.langs[0] === 'en' ? 'EN' : '中') + '</span>';
        return '<a class="nav-item' + active + '" href="#page=' + p.id + '" data-id="' + p.id + '"><span>' + p.title[state.lang] + '</span>' + badge + '</a>';
      }).join('');
      return '<div class="nav-group"><div class="nav-group-title">' + g[state.lang] + '</div>' + links + '</div>';
    }).join('');
    document.getElementById('nav').innerHTML = html || '<div class="nav-empty">无结果 / No results</div>';
  }
  function renderContent(){
    const p = pageMap[state.page] || DATA.pages[0];
    let body;
    if (p.content[state.lang]) {
      body = p.content[state.lang];
    } else {
      const a = p.langs[0];
      const note = state.lang === 'zh'
        ? '当前语言暂无本页面，以下显示' + (a === 'zh' ? '中文' : '英文') + '原文。'
        : 'This page is not available in English yet; showing the ' + (a === 'zh' ? 'Chinese' : 'English') + ' original.';
      body = '<div class="lang-notice">' + note + '</div>' + p.content[a];
    }
    document.getElementById('article').innerHTML = body;
    document.getElementById('crumb').innerHTML = '<strong>' + p.title[state.lang] + '</strong>';
    applyChrome();
    buildTOC();
  }
  function buildTOC(){
    const hs = Array.from(document.querySelectorAll('#article h2, #article h3'));
    const toc = document.getElementById('toc');
    if (!hs.length) { toc.innerHTML = ''; return; }
    toc.innerHTML = '<div class="toc-title">' + (state.lang === 'zh' ? '本页目录' : 'On this page') + '</div>' +
      hs.map(h => '<a class="toc-item ' + h.tagName.toLowerCase() + '" href="#page=' + state.page + '&h=' + encodeURIComponent(h.id) +
        '" data-target="' + h.id + '">' + h.textContent.replace(/#$/, '') + '</a>').join('');
  }
  function scrollToAnchor(id){
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'});
  }
  function renderAll(){ renderNav(); renderContent(); }

  document.getElementById('search').addEventListener('input', e => { state.query = e.target.value.trim(); renderNav(); });
  document.getElementById('langSeg').addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b) return;
    state.lang = b.dataset.lang;
    localStorage.setItem('gpevo-lang', state.lang);
    renderAll();
  });
  document.getElementById('themeBtn').addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    setTheme(next);
  });
  document.getElementById('menuBtn').addEventListener('click', () => document.getElementById('sidebar').classList.toggle('open'));
  document.getElementById('article').addEventListener('click', e => {
    if (!e.target.classList.contains('copy-btn')) return;
    const code = e.target.closest('.code-block').querySelector('code').textContent;
    const done = () => { e.target.textContent = state.lang === 'zh' ? '已复制' : 'Copied'; setTimeout(() => e.target.textContent = state.lang === 'zh' ? '复制' : 'Copy', 1500); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(code).then(done).catch(() => fallbackCopy(code, done));
    else fallbackCopy(code, done);
  });
  function fallbackCopy(text, done){
    const ta = document.createElement('textarea');
    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); done(); } catch (_) {}
    document.body.removeChild(ta);
  }
  window.addEventListener('hashchange', () => {
    const h = readHash();
    if (h.page !== state.page) { state.page = h.page; renderAll(); document.getElementById('scroller').scrollTop = 0; }
    if (h.anchor) setTimeout(() => scrollToAnchor(h.anchor), 60);
  });

  setTheme(localStorage.getItem('gpevo-theme') || 'light');
  const init = readHash();
  state.page = pageMap[init.page] ? init.page : 'readme';
  renderAll();
  if (init.anchor) setTimeout(() => scrollToAnchor(init.anchor), 80);
})();
</script>
</body>
</html>
"""


def main() -> None:
    data = {"pages": collect_pages(), "groups": GROUPS}
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    blob = blob.replace("</", "<\\/")  # avoid closing the script tag
    OUT.write_text(SHELL.replace("__DATA__", blob), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes, {len(data['pages'])} pages)")


if __name__ == "__main__":
    main()
