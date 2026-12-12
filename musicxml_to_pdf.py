"""Convert MusicXML (.musicxml / .xml / .mxl) to PDF so you can read the scores.

    python musicxml_to_pdf.py score.musicxml            -> score.pdf
    python musicxml_to_pdf.py score.mxl -o out.pdf
    python musicxml_to_pdf.py folder/ -o pdfs/          -> one PDF per file
    python musicxml_to_pdf.py score.musicxml --engine builtin

TWO ENGINES
-----------
verovio  (recommended): real engraving. Verovio is an open-source score
         renderer that reads MusicXML and draws proper notation as SVG; this
         script turns the SVG pages into a PDF.
         Install: pip install verovio lxml
         Verovio's SVG pages are printed to PDF with headless Microsoft Edge
         or Google Chrome (already on most computers; found automatically).
builtin  (fallback, needs only lxml + matplotlib): a simple drawing of the
         notes on staves. Good enough to CHECK pitches, rhythms, rests and
         barlines in monophonic files; it is not publication-quality
         engraving. It ignores beams, ties, slurs, dynamics and key
         signatures (shown as a text label), and draws multiple voices in
         the order they appear in the file.

--engine auto (default) uses verovio if it works, otherwise builtin.
"""
import argparse
import io
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from lxml import etree

# ---------------------------------------------------------------------------
# Reading the file (handles plain XML and zipped .mxl)
# ---------------------------------------------------------------------------


def read_musicxml_bytes(path):
    path = Path(path)
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path) as z:
            # container.xml names the real score file inside the zip
            container = etree.fromstring(z.read("META-INF/container.xml"))
            rootfile = container.xpath("//*[local-name()='rootfile']/@full-path")[0]
            return z.read(rootfile)
    return path.read_bytes()


# ---------------------------------------------------------------------------
# ENGINE 1: Verovio
# ---------------------------------------------------------------------------


def _find_browser():
    """Edge/Chrome/Chromium: used headless to print the SVG pages to PDF.
    Browsers draw Verovio's SVG exactly; Windows always has Edge."""
    for name in ("msedge", "google-chrome", "chrome", "chromium", "chromium-browser"):
        p = shutil.which(name)
        if p:
            return p
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def _svgs_to_pdf_browser(svgs, out_pdf, browser):
    out_pdf = Path(out_pdf).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        pages = "\n".join(f'<div class="pg">{svg}</div>' for svg in svgs)
        html = ("<!doctype html><meta charset='utf-8'><style>"
                "@page{size:A4;margin:0} html,body{margin:0;padding:0}"
                ".pg{width:210mm;height:297mm;overflow:hidden;page-break-after:always}"
                ".pg>svg{width:210mm;height:297mm;display:block}"
                "</style><body>" + pages + "</body>")
        html_path = Path(tmp) / "score.html"
        html_path.write_text(html, encoding="utf-8")
        cmd = [browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
               "--print-to-pdf-no-header",
               f"--user-data-dir={Path(tmp) / 'profile'}",   # avoids clashing with an open browser
               f"--print-to-pdf={out_pdf}", html_path.as_uri()]
        if out_pdf.exists():
            out_pdf.unlink()
        subprocess.run(cmd, check=True, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not out_pdf.exists():
        raise RuntimeError("the browser did not produce a PDF")


def _svgs_to_pdf(svgs, out_pdf):
    """Turn a list of SVG strings (one per page) into one PDF."""
    # Option A: headless Edge/Chrome. Needs no pip packages.
    browser = _find_browser()
    if browser:
        _svgs_to_pdf_browser(svgs, out_pdf, browser)
        return
    # Option B: the rsvg-convert command (common on Linux/macOS).
    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for i, svg in enumerate(svgs):
                p = os.path.join(tmp, f"p{i:03d}.svg")
                Path(p).write_text(svg, encoding="utf-8")
                files.append(p)
            subprocess.run([rsvg, "-f", "pdf", "-o", str(out_pdf), *files], check=True)
        return
    # Option C: cairosvg (needs the Cairo C library; often missing on Windows).
    try:
        import cairosvg
        from pypdf import PdfWriter, PdfReader
        writer = PdfWriter()
        for svg in svgs:
            buf = io.BytesIO(cairosvg.svg2pdf(bytestring=svg.encode("utf-8")))
            for page in PdfReader(buf).pages:
                writer.add_page(page)
        with open(out_pdf, "wb") as f:
            writer.write(f)
        return
    except (ImportError, OSError):
        raise RuntimeError("no way to turn Verovio's SVG into a PDF: install "
                           "Microsoft Edge or Google Chrome")


def render_verovio(src, out_pdf):
    import verovio                                   # ImportError -> caller falls back
    tk = verovio.toolkit()
    tk.setOptions({
        "pageWidth": 2100, "pageHeight": 2970,       # A4 at Verovio's scale
        "scale": 45, "pageMarginTop": 60, "pageMarginBottom": 60,
        "pageMarginLeft": 60, "pageMarginRight": 60,
        "breaks": "auto", "adjustPageHeight": False,
    })
    if not tk.loadData(read_musicxml_bytes(src).decode("utf-8")):
        raise RuntimeError("Verovio could not read this MusicXML file")
    svgs = [tk.renderToSVG(p) for p in range(1, tk.getPageCount() + 1)]
    _svgs_to_pdf(svgs, out_pdf)


# ---------------------------------------------------------------------------
# ENGINE 2: built-in simple renderer (lxml + matplotlib)
# ---------------------------------------------------------------------------

STEP_INDEX = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
# Diatonic number of the BOTTOM staff line for each clef (octave*7 + step).
#   treble: E4 = 4*7+2 = 30     bass: G2 = 2*7+4 = 18    alto: F3 = 3*7+3 = 24
BOTTOM_LINE = {("G", 2): 30, ("F", 4): 18, ("C", 3): 24, ("C", 4): 22}
ACC_SYMBOL = {-2: "♭♭", -1: "♭", 0: "♮", 1: "♯", 2: "x"}
FILLED = {"quarter", "eighth", "16th", "32nd", "64th"}
FLAGS = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4}

PAGE_W, PAGE_H = 60.0, 84.9          # drawing units; 1 unit = one staff space
MARGIN_X = 4.0
SYSTEM_H = 14.0


def _text(el, path, default=None):
    r = el.xpath(path)
    return r[0].text if r and r[0].text is not None else default


def parse_parts(xml_bytes):
    """-> list of (part_name, [measure, ...]); measure = dict with events."""
    root = etree.fromstring(xml_bytes)
    for el in root.iter():                      # drop namespaces for easy xpath
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    names = {p.get("id"): _text(p, "part-name", p.get("id"))
             for p in root.xpath("//part-list/score-part")}
    parts = []
    for part in root.xpath("//part"):
        clef, fifths, beats = ("G", 2), 0, None
        measures = []
        for m in part.xpath("measure"):
            meas = {"number": m.get("number"), "events": [],
                    "clef": None, "time": None, "key": None}
            for a in m.xpath("attributes"):
                if a.xpath("clef"):
                    clef = (_text(a, "clef/sign", "G"), int(_text(a, "clef/line", 2)))
                    meas["clef"] = clef
                if a.xpath("time"):
                    meas["time"] = (_text(a, "time/beats"), _text(a, "time/beat-type"))
                if a.xpath("key"):
                    fifths = int(_text(a, "key/fifths", 0))
                    meas["key"] = fifths
            for n in m.xpath("note"):
                if n.xpath("grace"):
                    continue
                is_chord = bool(n.xpath("chord"))
                note = {"type": _text(n, "type", "quarter"),
                        "dots": len(n.xpath("dot")), "rest": bool(n.xpath("rest"))}
                if not note["rest"] and n.xpath("pitch"):
                    note["dia"] = (int(_text(n, "pitch/octave")) * 7
                                   + STEP_INDEX[_text(n, "pitch/step")])
                    note["alter"] = int(float(_text(n, "pitch/alter", 0)))
                    note["show_acc"] = bool(n.xpath("accidental")) or (
                        note["alter"] != 0 and fifths == 0)
                    note["acc"] = note["alter"]
                if is_chord and meas["events"] and not note["rest"]:
                    meas["events"][-1].append(note)
                else:
                    meas["events"].append([note])
            measures.append(meas)
        parts.append((names.get(part.get("id"), part.get("id")), measures))
    return parts


class Page:
    """Collects pages; draws one system (row of measures) at a time."""

    def __init__(self, pdf):
        import matplotlib.pyplot as plt
        self.plt, self.pdf = plt, pdf
        self.fig = self.ax = None
        self.y = 0.0

    def new_page(self):
        self.finish()
        self.fig = self.plt.figure(figsize=(8.27, 11.69))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, PAGE_W)
        self.ax.set_ylim(0, PAGE_H)
        self.ax.axis("off")
        self.y = PAGE_H - 6.0

    def finish(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            self.plt.close(self.fig)
            self.fig = None

    def ensure_room(self, h):
        if self.fig is None or self.y - h < 4.0:
            self.new_page()


def draw_system(pg, measures, clef, time_sig, fifths, first_system):
    from matplotlib.patches import Ellipse, Rectangle
    ax = pg.ax
    pg.ensure_room(SYSTEM_H)
    base = pg.y - 6.0                       # y of the bottom staff line
    x_left, x_right = MARGIN_X, PAGE_W - MARGIN_X
    bottom_dia = BOTTOM_LINE.get(clef, 30)

    for i in range(5):                      # staff lines
        ax.plot([x_left, x_right], [base + i] * 2, color="black", lw=0.6, zorder=1)
    ax.plot([x_left] * 2, [base, base + 4], color="black", lw=1.0)
    ax.text(x_left + 0.6, base + 2, f"{clef[0]}", fontsize=15, style="italic",
            family="serif", va="center", ha="left")
    x = x_left + 3.6
    if time_sig and time_sig[0]:
        ax.text(x, base + 3, time_sig[0], fontsize=13, weight="bold", ha="center", va="center")
        ax.text(x, base + 1, time_sig[1], fontsize=13, weight="bold", ha="center", va="center")
        x += 2.4
    if first_system and fifths:
        ax.text(x, base + 4.9, f"key: {abs(fifths)}{chr(0x266f) if fifths > 0 else chr(0x266d)}",
                fontsize=6, color="gray", ha="left")
    x += 1.0

    avail = x_right - x
    widths = [max(5.0, 2.4 * len(m["events"]) + 2.5) for m in measures]
    scale = avail / sum(widths)
    for meas, w in zip(measures, widths):
        w *= scale
        ax.text(x + 0.1, base + 4.9, str(meas["number"]), fontsize=6, color="gray")
        n_ev = max(len(meas["events"]), 1)
        for k, ev in enumerate(meas["events"]):
            ex = x + 1.6 + (k + 0.5) * (w - 2.6) / n_ev
            if ev[0]["rest"]:
                draw_rest(ax, ex, base, ev[0])
                continue
            ys = [base + (n["dia"] - bottom_dia) / 2.0 for n in ev]
            for n, ny in zip(ev, ys):
                for ly in ledger_positions(ny, base):
                    ax.plot([ex - 1.0, ex + 1.0], [ly] * 2, color="black", lw=0.6)
                hollow = n["type"] not in FILLED
                ax.add_patch(Ellipse((ex, ny), 1.25, 0.95, angle=20,
                                     facecolor="white" if hollow else "black",
                                     edgecolor="black", lw=0.8, zorder=3))
                if n["show_acc"]:
                    ax.text(ex - 1.5, ny, ACC_SYMBOL.get(n["acc"], ""), fontsize=15,
                            ha="center", va="center")
                # a dot sits in a space: nudge up if the note is on a line
                on_line = abs((ny - base) - round(ny - base)) < 1e-6
                for d in range(n["dots"]):
                    ax.add_patch(Ellipse((ex + 1.1 + 0.6 * d, ny + (0.5 if on_line else 0)),
                                         0.3, 0.3, color="black"))
            if ev[0]["type"] != "whole":
                draw_stem(ax, ex, ys, base, ev[0]["type"])
        x += w
        ax.plot([x] * 2, [base, base + 4], color="black", lw=0.9)
    pg.y -= SYSTEM_H


def ledger_positions(ny, base):
    out, y = [], base - 1
    while y >= ny - 0.26:
        out.append(y)
        y -= 1
    y = base + 5
    while y <= ny + 0.26:
        out.append(y)
        y += 1
    return out


def draw_stem(ax, ex, ys, base, ntype):
    up = (sum(ys) / len(ys)) < base + 2
    if up:
        x, y0, y1 = ex + 0.58, min(ys), max(ys) + 3.3
        sign = -1
    else:
        x, y0, y1 = ex - 0.58, max(ys), min(ys) - 3.3
        sign = 1
    ax.plot([x, x], [y0, y1], color="black", lw=0.9, zorder=2)
    for f in range(FLAGS.get(ntype, 0)):
        yf = y1 + sign * 0.7 * f
        ax.plot([x, x + 1.0], [yf, yf + sign * 1.3], color="black", lw=1.1)


def draw_rest(ax, ex, base, note):
    from matplotlib.patches import Rectangle
    t = note["type"]
    if t == "whole":
        ax.add_patch(Rectangle((ex - 0.7, base + 3 - 0.5), 1.4, 0.5, color="black"))
    elif t == "half":
        ax.add_patch(Rectangle((ex - 0.7, base + 2), 1.4, 0.5, color="black"))
    else:
        n = FLAGS.get(t, 0)
        ys = [base + 3.2, base + 2.4, base + 1.6, base + 0.9]
        ax.plot([ex - 0.4, ex + 0.4, ex - 0.4, ex + 0.3], ys, color="black", lw=1.4)
        for i in range(n):
            ax.add_patch(__import__("matplotlib").patches.Circle(
                (ex + 0.7, base + 3.0 - 0.8 * i), 0.22, color="black"))


def render_builtin(src, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    parts = parse_parts(read_musicxml_bytes(src))
    if not parts:
        raise RuntimeError("no <part> found; is this a MusicXML file?")
    with PdfPages(out_pdf) as pdf:
        pg = Page(pdf)
        pg.new_page()
        pg.ax.text(PAGE_W / 2, PAGE_H - 3, Path(src).name, ha="center", fontsize=11)
        pg.y -= 2.0
        for name, measures in parts:
            pg.ensure_room(SYSTEM_H + 2)
            pg.ax.text(MARGIN_X, pg.y - 0.5, name or "", fontsize=9, weight="bold")
            pg.y -= 1.5
            clef, time_sig, fifths = ("G", 2), None, 0
            i, first = 0, True
            while i < len(measures):
                row, used = [], 0.0
                while i < len(measures):          # pack measures into a system
                    m = measures[i]
                    if m["clef"]:
                        clef = m["clef"]
                    if m["time"]:
                        time_sig = m["time"]
                    if m["key"] is not None:
                        fifths = m["key"]
                    w = max(5.0, 2.4 * len(m["events"]) + 2.5)
                    if row and used + w > PAGE_W - 2 * MARGIN_X - 7:
                        break
                    row.append(m)
                    used += w
                    i += 1
                draw_system(pg, row, clef, time_sig, fifths, first)
                first = False
        pg.finish()


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def convert(src, out_pdf, engine="auto"):
    src, out_pdf = Path(src), Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    if engine in ("auto", "verovio"):
        try:
            render_verovio(src, out_pdf)
            return "verovio"
        except ImportError:
            if engine == "verovio":
                raise SystemExit("verovio is not installed: pip install verovio cairosvg pypdf")
        except Exception as e:                       # fall back, but say why
            if engine == "verovio":
                raise
            print(f"  verovio failed ({e}); using builtin renderer", file=sys.stderr)
    render_builtin(src, out_pdf)
    return "builtin"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", help="MusicXML file (.musicxml/.xml/.mxl) or a folder of them")
    ap.add_argument("-o", "--output", help="output PDF (file input) or folder (folder input)")
    ap.add_argument("--engine", choices=["auto", "verovio", "builtin"], default="auto")
    a = ap.parse_args()

    src = Path(a.input)
    if src.is_dir():
        out_dir = Path(a.output) if a.output else src
        files = sorted(p for p in src.iterdir()
                       if p.suffix.lower() in (".musicxml", ".xml", ".mxl"))
        for f in files:
            used = convert(f, out_dir / (f.stem + ".pdf"), a.engine)
            print(f"{f.name} -> {f.stem}.pdf  [{used}]")
    else:
        out = Path(a.output) if a.output else src.with_suffix(".pdf")
        used = convert(src, out, a.engine)
        print(f"{src.name} -> {out}  [{used}]")


if __name__ == "__main__":
    main()