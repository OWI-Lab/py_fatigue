"""Stage the dependencies for the Handbook's WebAssembly exports."""

import re
import shutil
import tomllib
from html import escape
from os.path import relpath
from pathlib import Path
from shlex import join
from tempfile import TemporaryDirectory

from invoke import Context
from marimo._pyodide.pyodide_constraints import PYODIDE_VERSION
from packaging.version import Version

NOTEBOOK_TOPICS = {
    None: ("getting-started", "development-guide"),
    "Cycle counting": ("rainflow-counting", "cycle-count-aggregation"),
    "Mean stress correction": ("mean-stress-and-equivalent-loads",),
    "Stress-life fatigue": (
        "sn-curves-and-miner-damage",
        "nonlinear-damage",
        "tubular-stress-life",
    ),
    "Crack growth": (
        "plate-stress-intensity",
        "nasgro-growth-rate",
        "crack-growth",
        "synthetic-signal-to-failure",
        "through-crack-growth",
        "surface-crack-growth",
        "afgrow-fac1-sif-history",
        "plate-crack-growth",
        "afgrow-fac1-loaded-hole",
        "afgrow-blend-out-repair",
    ),
}


def populate_notebook_workspace(page: Path, titles: dict[str, str]) -> None:
    """Insert the topic index into the rendered Zensical workspace page."""
    if sorted(slug for slugs in NOTEBOOK_TOPICS.values() for slug in slugs) != (
        sorted(titles)
    ):
        raise ValueError("Assign each browser notebook to one Handbook topic")
    groups = []
    for topic, slugs in NOTEBOOK_TOPICS.items():
        links = "\n".join(
            f'<li class="md-nav__item"><a class="md-nav__link" id="{slug}" '
            f'href="#{slug}" data-notebook="{slug}.html">'
            f'<span class="md-ellipsis">{escape(titles[slug])}</span></a></li>'
            for slug in slugs
        )
        if topic is None:
            groups.append(links)
            continue
        groups.append(
            '<li class="md-nav__item marimo-notebook-topic">'
            f'<p class="marimo-notebook-topic-label">{escape(topic)}</p>'
            f'<ul class="md-nav__list">{links}</ul></li>'
        )
    html = page.read_text(encoding="utf-8")
    start = html.index("<!-- notebook-index -->") + len(
        "<!-- notebook-index -->"
    )
    end = html.index("<!-- /notebook-index -->", start)
    page.write_text(
        html[:start] + "\n" + "\n".join(groups) + "\n" + html[end:],
        encoding="utf-8",
    )


def build_fatigue_wheel(context: Context, destination: Path) -> Path:
    """Cross-build the checkout using the exporter's Pyodide release."""
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    version = Version(project["project"]["version"])
    python_tag = PYODIDE_VERSION.split(".", 1)[0]
    python = f"{python_tag[0]}.{python_tag[1:]}"
    pyodide = [
        "uvx",
        "--python",
        python,
        "--from",
        "pyodide-build==0.39.4",
        "pyodide",
    ]
    context.run(join([*pyodide, "xbuildenv", "install", PYODIDE_VERSION]))
    context.run(join([*pyodide, "build", ".", "--outdir", str(destination)]))
    (wheel,) = destination.glob(f"py_fatigue-{version}-*wasm32.whl")
    return wheel


def build_examples_wheel(context: Context, directory: Path) -> Path:
    """Package the shared examples and their plotting font for Pyodide."""
    project = directory / "examples"
    package = project / "py_fatigue_examples"
    shutil.copytree(
        "notebooks/_examples",
        package,
        ignore=shutil.ignore_patterns("__pycache__", "__marimo__"),
    )
    (package / "__init__.py").write_text(
        '"""Shared Py-Fatigue Handbook examples."""\n', encoding="utf-8"
    )
    fonts = Path("docs/stylesheets/fonts")
    for name in ("IBMPlexMono-Regular.ttf", "OFL.txt"):
        shutil.copyfile(fonts / name, package / name)
    (project / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["hatchling"]\n'
        'build-backend = "hatchling.build"\n\n'
        '[project]\nname = "py-fatigue-examples"\nversion = "0.1.0"\n'
        'requires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    context.run(
        join(
            [
                "uv",
                "build",
                "--wheel",
                "--out-dir",
                str(directory),
                str(project),
            ]
        )
    )
    (wheel,) = directory.glob("py_fatigue_examples-*-py3-none-any.whl")
    return wheel


def export_browser_notebooks(
    context: Context, notebooks: dict[Path, str], destination: Path
) -> None:
    """Export the catalogue with one shared pair of local wheels."""
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    output_limit = project["tool"]["marimo"]["runtime"]["output_max_bytes"]
    catalogue = Path("docs/user/notebooks.md").read_text(encoding="utf-8")
    links = re.findall(
        r"\[([^\]\n]+)\]\(\.\./notebooks/browser/index\.html#([a-z0-9-]+)\)",
        catalogue,
    )
    if sorted(slug for _, slug in links) != sorted(notebooks.values()):
        raise ValueError("The Handbook catalogue must list every notebook once")
    with TemporaryDirectory(prefix="wasm-notebooks-", dir="_build") as name:
        directory = Path(name).resolve()
        fatigue = build_fatigue_wheel(context, directory)
        examples = build_examples_wheel(context, directory)
        metadata = (
            "# /// script\n"
            "# dependencies = [\n"
            f'#   "py-fatigue @ {fatigue.as_uri()}",\n'
            f'#   "py-fatigue-examples @ {examples.as_uri()}",\n'
            "# ]\n"
            "# ///\n\n"
        )
        for source, slug in notebooks.items():
            code = source.read_text(encoding="utf-8")
            code = code.replace(
                "from notebooks._examples.", "from py_fatigue_examples."
            ).replace("from _examples.", "from py_fatigue_examples.")
            if slug == "getting-started":
                code = re.sub(
                    r"(?<=\]\()([\w./-]+\.html)(?=[#)])",
                    lambda match: relpath(
                        source.parent / match[1], destination
                    ),
                    code,
                )
            # The staged source cannot resolve its original CSS path.
            code = re.sub(r'css_file="[^"]+",?', "", code)
            notebook = directory / f"{slug}.py"
            notebook.write_text(metadata + code, encoding="utf-8")
            page = destination / f"{slug}.html"
            context.run(
                join(
                    [
                        "marimo",
                        "export",
                        "html-wasm",
                        str(notebook),
                        "--mode",
                        "edit",
                        "--force",
                        "-o",
                        str(page),
                    ]
                )
            )
            # marimo exports its default runtime config into both HTML records.
            html, replaced = re.subn(
                r'((?:"|&quot;)output_max_bytes(?:"|&quot;):\s*)\d+',
                rf"\g<1>{output_limit}",
                page.read_text(encoding="utf-8"),
            )
            if not replaced:
                raise ValueError(f"No marimo output limit found in {page}")
            html = html.replace(
                '<html lang="en">',
                '<html lang="en" class="docs-browser-notebook">',
                1,
            )
            html = html.replace(
                "</head>",
                '<link rel="stylesheet" href="../../stylesheets/custom.css">\n'
                "</head>",
                1,
            )
            page.write_text(html, encoding="utf-8")

    populate_notebook_workspace(
        destination / "index.html", {slug: title for title, slug in links}
    )
