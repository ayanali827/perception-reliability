"""Submission package: one folder per deliverable of the brief, then one zip.

Deliverables (brief, section 3) and where each comes from:
  1 Architecture diagram          figures/architecture.{png,svg} + report section 4
  2 Evaluation methodology        report section 5
  3 Experimental demonstration    report section 6 and Appendices A, B + result figures
  4 Failure analysis              report section 7
  5 Technical report              report/report.{pdf,docx}
  6 Code with instructions        the repository (git archive of HEAD), README.md
The section documents are cut from the same filled text as the report, so every number in them
comes from results/ exactly as in the report. Run src/build_report.py first.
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

from build_report import BROWSERS, REPORT, fill, references
from build_tables import tables, values
from common import ROOT, load_config, make_parser, setup_logging

NAME = "Ayan_Ali_Saleem_Perception_Assessment"
TITLE = "Design of a Perception Model Evaluation and Reliability Framework for Automotive Applications"
AUTHOR = "Ayan Ali Saleem, Lecturer in Computer Science, SZABIST Hyderabad"
CODE_PATHS = ["README.md", "LICENSE", "run_all.sh", ".gitignore", "configs", "splits", "src", "tests", "setup",
              "docs/references.md", "docs/corruptions.md", "results", "figures", "report", ":!report/report_outline.md"]
# folder, document title, report sections (heading prefixes), extra files copied from the repository
DELIVERABLES = [
    ("1_Architecture_Diagram", "Technical Architecture", ["4."], ["figures/architecture.png", "figures/architecture.svg"]),
    ("2_Evaluation_Methodology", "Evaluation Methodology", ["5."], []),
    ("3_Experimental_Demonstration", "Experimental Demonstration", ["6.", "Appendix A", "Appendix B"],
     [f"figures/{n}.png" for n in ("ap_vs_severity", "rce_heatmap", "recall_breakdown", "miscalibration",
                                   "reliability_diagrams", "runtime_breakdown", "monitor_correlation", "qualitative_scenes")]),
    ("4_Failure_Analysis", "Failure Analysis", ["7."], []),
]


def sections(text: str) -> dict[str, str]:
    """Split the filled report at level-2 headings; key = heading text."""
    body = text.split("\n---\n", 1)[1] if text.startswith("---") else text
    if '<div class="appendix">' in body:                  # drop the appendix wrapper (its </div> is the last one)
        head, tail = body.replace('<div class="appendix">\n', "").rsplit("</div>", 1)
        body = head + tail
    parts = re.split(r"^(?=## )", body, flags=re.MULTILINE)
    return {p.splitlines()[0][3:].strip(): re.sub(r"^:::.*$", "", p, flags=re.MULTILINE) for p in parts if p.startswith("## ")}


def document(title: str, chosen: list[str], parts: dict[str, str]) -> str:
    """A stand-alone document: header, the chosen sections and, if anything is cited, the references."""
    text = "\n".join(v for k, v in parts.items() if any(k.startswith(c) for c in chosen))
    if re.search(r"\[\d+(, \d+)*\]", text):
        text += "\n" + next(v for k, v in parts.items() if k.startswith("10."))
    head = f'---\ntitle: "{title}"\nsubtitle: "{TITLE}"\nauthor: "{AUTHOR}"\ndate: "January 2027"\nlang: en-GB\n---\n\n'
    return head + text


def to_pdf(markdown: str, pdf: Path, tmp: Path) -> None:
    """Pandoc to HTML with the report style, then print with a headless browser."""
    pandoc = shutil.which("pandoc") or str(Path(sys.executable).parent / "pandoc")
    html = tmp / (pdf.stem + ".html")
    subprocess.run([pandoc, "--from", "markdown", "--resource-path", str(REPORT), "--standalone", "--embed-resources",
                    "--math-method=mathml", "--css", str(REPORT / "report.css"), "-o", str(html)],
                   input=markdown, text=True, check=True)
    browser = next(filter(None, map(shutil.which, BROWSERS)))
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()],
                   check=True, env=env, capture_output=True, timeout=120)


def index() -> str:
    return f"""# {TITLE}

{AUTHOR}

This package contains the deliverables listed in the assessment brief.

| Folder | Deliverable | Content |
|:--|:--|:--|
| `1_Architecture_Diagram` | Technical architecture diagram | diagram (PNG, SVG) and its description (PDF) |
| `2_Evaluation_Methodology` | Evaluation methodology with defined metrics | metrics with formulas, test conditions, uncertainty (PDF) |
| `3_Experimental_Demonstration` | Small experimental demonstration on public data | results on KITTI (PDF), all result figures |
| `4_Failure_Analysis` | Failure analysis, at least three scenarios | five failure scenarios and runtime monitors (PDF) |
| `5_Technical_Report` | Technical report | approach, findings, limitations, recommendations (PDF, Word) |
| `6_Code` | Code with instructions for execution | complete project; start with `README.md` |

Start with `5_Technical_Report/Technical_Report.pdf`. Folders 1 to 4 contain the matching parts of
the report as separate documents. All numbers come from the result files in
`6_Code/perception-reliability/results/`.

Data used: the public KITTI object detection dataset (not included, see `6_Code/perception-reliability/README.md`).
"""


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    log = setup_logging(cfg, "build_submission")
    out = ROOT / "submission"
    zip_path = out / f"{NAME}.zip"
    if zip_path.exists() and not args.force:
        log.info("%s exists; skipping (use --force)", zip_path)
        return
    numbers = values(cfg)
    blocks = {"references": references(ROOT / "docs" / "references.md"),
              **{f"table:{k}": v for k, v in tables(cfg, numbers).items()}}
    text, _ = fill((REPORT / "report.md").read_text(), numbers, blocks)
    text = re.sub(r"(?<=\d) (?=%)", "\u00a0", text)
    parts = sections(text)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        top = tmp / NAME
        for folder, title, chosen, extra in DELIVERABLES:
            (top / folder).mkdir(parents=True)
            to_pdf(document(title, chosen, parts), top / folder / f"{title.replace(' ', '_')}.pdf", tmp)
            for f in extra:
                shutil.copy2(ROOT / f, top / folder / Path(f).name)
        (top / "5_Technical_Report").mkdir()
        for suffix in ("pdf", "docx"):
            shutil.copy2(REPORT / f"report.{suffix}", top / "5_Technical_Report" / f"Technical_Report.{suffix}")
        code = tmp / "code.zip"
        subprocess.run(["git", "archive", "--format=zip", "--prefix=perception-reliability/", "-o", str(code), "HEAD", *CODE_PATHS],
                       cwd=ROOT, check=True)
        with zipfile.ZipFile(code) as z:
            z.extractall(top / "6_Code")
        (top / "README.md").write_text(index())
        out.mkdir(exist_ok=True)
        zip_path.unlink(missing_ok=True)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(top.rglob("*")):
                z.write(f, f.relative_to(tmp))
    log.info("wrote %s", zip_path)


if __name__ == "__main__":
    main()
