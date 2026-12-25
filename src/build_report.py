"""Build the report: fill the numbers into ``report/report.md`` and export PDF, Word and HTML.

``report/report.md`` is the text to edit. It contains ``{{key}}`` for a number (see
``src/build_tables.py``), ``{{table:name}}`` for a table and ``{{references}}`` for the entries of
``docs/references.md``. An unknown key stops the build, so no number can be missing or invented.

Output in ``report/``: ``report.pdf``, ``report.docx``, ``report.html`` and
``tables/numbers_used.md``, which lists every number in the text with its source file.
The PDF is printed from the HTML by Chrome, because no LaTeX installation is needed this way.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from build_tables import TABLES, Value, tables, values
from common import ROOT, load_config, make_parser, setup_logging

REPORT = ROOT / "report"
TOKEN = re.compile(r"\{\{([^{}]+)\}\}")
BROWSERS = ("google-chrome", "chromium", "chromium-browser")


def fill(source: str, numbers: dict[str, Value], blocks: dict[str, str]) -> tuple[str, list[str]]:
    """Replace every token; return the text and the keys of the numbers used, in order."""
    used: list[str] = []

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in blocks:
            return blocks[key]
        used.append(key)
        return numbers[key][0]

    unknown = {k for k in TOKEN.findall(source)} - numbers.keys() - blocks.keys()
    if unknown:
        raise KeyError(f"report.md uses unknown keys: {sorted(unknown)}")
    return TOKEN.sub(replace, source), list(dict.fromkeys(used))


def references(path: Path) -> str:
    """Numbered entries of the reference file as [n] paragraphs."""
    entries = re.findall(r"^(\d+)\. (.+)$", path.read_text(), re.MULTILINE)
    linked = [(n, re.sub(r"(https?://\S+)", r"<\1>", text)) for n, text in entries]
    return '<div class="references">\n\n' + "\n\n".join(f"\\[{n}\\] {text}" for n, text in linked) + "\n\n</div>"


HEADLINE = """{{table:clean}}

- With 8 of 64 LiDAR beams, PointPillars falls from {{pp.clean.ap}} to {{pp.beam_reduction_s5.ap}} AP.
- Late fusion changes the clean AP by {{gain.clean}} (95 % interval {{ci.clean}}), so it gives no measurable gain.
- The full pipeline needs {{rt.fus.mean}} ms per frame on average and {{rt.fus.p95}} ms at the 95th percentile.
"""


def update_readme(path: Path, numbers: dict[str, Value], blocks: dict[str, str]) -> None:
    """Write the headline results between the two result marks of the README."""
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    head, rest = path.read_text().split(start)
    body = re.sub(r"^Table: Table \d+: ", "", fill(HEADLINE, numbers, blocks)[0], flags=re.MULTILINE)
    path.write_text(f"{head}{start}\n{body}{end}{rest.split(end)[1]}")


def word_template(pandoc: str, path: Path) -> None:
    """Pandoc's default Word template, changed to A4, 18 mm margins and smaller text.

    Word measures pages in twentieths of a point (20 mm = 1134) and fonts in half points.
    """
    default = subprocess.run([pandoc, "--print-default-data-file", "reference.docx"], capture_output=True, check=True).stdout
    source = path.with_suffix(".default")
    source.write_bytes(default)
    page = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1021" w:right="1021" w:bottom="1021" '
            'w:left="1021" w:header="567" w:footer="567" w:gutter="0"/></w:sectPr>')
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as new:
        for name in old.namelist():
            data = old.read(name)
            if name == "word/document.xml":
                text = re.sub(r"<w:sectPr\b.*?</w:sectPr>|<w:sectPr\s*/>", "", data.decode(), flags=re.DOTALL)
                data = text.replace("</w:body>", page + "</w:body>").encode()
            elif name == "word/styles.xml":
                text = re.sub(r'(<w:docDefaults>.*?<w:sz w:val=")\d+', r"\g<1>20", data.decode(), count=1, flags=re.DOTALL)
                data = text.encode()
            new.writestr(name, data)


def main() -> None:
    args = make_parser("Fill in and export the report.").parse_args()
    cfg = load_config(args.config)
    log = setup_logging(cfg, "build_report")
    numbers = values(cfg)
    TABLES.mkdir(parents=True, exist_ok=True)
    blocks = {"references": references(ROOT / "docs" / "references.md")}
    for name, text in tables(cfg, numbers).items():
        (TABLES / f"{name}.md").write_text(text)
        blocks[f"table:{name}"] = text
    text, used = fill((REPORT / "report.md").read_text(), numbers, blocks)
    text = re.sub(r"(?<=\d) (?=%)", "\u00a0", text)         # keep number and % on one line
    (TABLES / "numbers_used.md").write_text("\n".join(
        ["| Key | Value in the report | Source |", "|:--|:--|:--|", *(f"| {k} | {numbers[k][0]} | {numbers[k][1]} |" for k in used), ""]))

    update_readme(ROOT / "README.md", numbers, blocks)
    pandoc = shutil.which("pandoc") or str(Path(sys.executable).parent / "pandoc")
    run = lambda *options: subprocess.run([pandoc, "--from", "markdown", "--resource-path", str(REPORT), *options],
                                          input=text, text=True, check=True)
    html, pdf = REPORT / "report.html", REPORT / "report.pdf"
    run("--standalone", "--embed-resources", "--math-method=mathml", "--css", str(REPORT / "report.css"), "-o", str(html))
    with tempfile.TemporaryDirectory() as tmp:
        template = Path(tmp) / "template.docx"
        word_template(pandoc, template)
        run("--reference-doc", str(template), "-o", str(REPORT / "report.docx"))
    browser = next(filter(None, map(shutil.which, BROWSERS)), None)
    if browser is None:
        raise FileNotFoundError(f"no browser for the PDF export (looked for {', '.join(BROWSERS)}); {html} is ready to print")
    pdf.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()],
                   check=True, env=env, capture_output=True, timeout=120)
    log.info("wrote report.pdf, report.docx and report.html; %d numbers from %d result files", len(used),
             len({numbers[k][1] for k in used}))


if __name__ == "__main__":
    main()
