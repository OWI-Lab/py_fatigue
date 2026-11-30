import re
import shutil
from pathlib import Path
from shlex import quote
from tempfile import TemporaryDirectory
from textwrap import dedent

from invoke import Context, task

from scripts.assemble_docs import add_doc_redirects

from .system import DOCS_BUILD_DIR


@task
def clean(context):
    """Remove the documentation build."""
    shutil.rmtree(DOCS_BUILD_DIR, ignore_errors=True)


@task
def getting_started(context: Context) -> None:
    """Export the Getting Started guide and its runnable notebook source."""
    guide = Path("notebooks/guides/getting-started.md").read_text(
        encoding="utf-8"
    )
    guide = re.sub(r"^```[ \t]*python[ \t]*$", "```{python}", guide, flags=re.M)
    guide = re.sub(r"(\]\([^():]+)\.md(?=[#)])", r"\1.html", guide)
    guide = re.sub(
        r'^=== "([^"]+)"\n\n((?:^    [^\n]*\n)+)',
        lambda match: f"**{match[1]}**\n\n{dedent(match[2])}",
        guide,
        flags=re.M,
    )
    destination = Path(DOCS_BUILD_DIR) / "user/getting-started-notebook.py"
    destination.parent.mkdir(parents=True, exist_ok=True)
    stylesheet = Path(DOCS_BUILD_DIR) / "stylesheets/custom.css"
    stylesheet.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile("docs/stylesheets/custom.css", stylesheet)
    with TemporaryDirectory() as temporary:
        markdown = Path(temporary) / "getting-started.md"
        markdown.write_text(
            "```{python}\nimport marimo as mo\n"
            "from notebooks._examples.charts import plot_views\n"
            "from notebooks._examples.synthetic import display_indices\n"
            "```\n\n" + guide,
            encoding="utf-8",
        )
        context.run(
            f"marimo convert {quote(str(markdown))} -o {quote(str(destination))}"
        )
    source = destination.read_text(encoding="utf-8")
    source = source.replace(
        "app = marimo.App()",
        'app = marimo.App(width="full", css_file="../stylesheets/custom.css")',
        1,
    )
    source = source.replace(
        "@app.cell\ndef _():", "@app.cell(hide_code=True)\ndef _():", 1
    )
    destination.write_text(source, encoding="utf-8")
    context.run(
        f"marimo check --fix --unsafe-fixes --select MF004 "
        f"{quote(str(destination))}"
    )
    context.run(
        f"marimo export html {quote(str(destination))} "
        f"-o {quote(str(destination.with_suffix('.html')))} --force"
    )


def notebook_sources() -> list[Path]:
    """List the current Handbook notebooks in lesson order."""
    notebook_root = Path("notebooks")
    notebooks = sorted(notebook_root.glob("*.py"))
    notebooks.extend(sorted(notebook_root.glob("tutorials/[0-9][0-9]-*.py")))
    archived = {
        "30-legacy_paris_growth.py",
        "37-afgrow_merc3_growth_sensitivity.py",
        "20-pipe_paris_growth.py",
        "40-afgrow_merc3_longeron.py",
    }
    return [notebook for notebook in notebooks if notebook.name not in archived]


def notebook_slugs() -> dict[Path, str]:
    """Map notebook source paths to their published names."""
    return {
        notebook: notebook.stem.partition("-")[2].replace("_", "-")
        for notebook in notebook_sources()
    }


@task
def browser(context: Context) -> None:
    """Build and export the browser-run Handbook notebooks."""
    from scripts.wasm_notebooks import export_browser_notebooks

    build_dir = Path(DOCS_BUILD_DIR)
    destination = build_dir / "notebooks/browser"
    workspace = destination / "index.html"
    if (
        not workspace.is_file()
        or "<!-- notebook-index -->"
        not in workspace.read_text(encoding="utf-8")
    ):
        context.run("zensical build")
    starter = build_dir / "user/getting-started-notebook.py"
    if not starter.is_file():
        getting_started(context)
    export_browser_notebooks(
        context,
        {starter: "getting-started", **notebook_slugs()},
        destination,
    )


@task
def build(context: Context) -> None:
    """Build the documentation and export the example notebooks."""
    context.run("zensical build --clean")
    getting_started(context)
    for notebook, title in notebook_slugs().items():
        relative = notebook.relative_to("notebooks")
        destination = (
            Path(DOCS_BUILD_DIR)
            / "notebooks"
            / relative.parent
            / f"{title}.html"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        context.run(
            f'marimo export html "{notebook}" -o "{destination}" --force'
        )
    browser(context)
    add_doc_redirects(Path(DOCS_BUILD_DIR))


@task
def notebooks(context: Context) -> None:
    """Run the Handbook examples in a local marimo gallery."""
    getting_started(context)
    sources = [
        Path(DOCS_BUILD_DIR) / "user/getting-started-notebook.py",
        *notebook_sources(),
    ]
    paths = " ".join(quote(str(path)) for path in sources)
    context.run(
        "marimo run --host 127.0.0.1 --port 8766 --headless --include-code "
        + paths
    )


@task(default=True)
def serve(context):
    """Run the Zensical development server."""
    context.run(f"zensical serve --dev-addr localhost:{context.start_port + 1}")
