"""Assemble the GitHub Pages tree with preserved documentation versions."""

import argparse
from html import escape
import json
import os
import re
import shutil
from pathlib import Path

VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:rc(\d+))?")
PICKER = "docs-versions.js"
PAGE_MOVES = {
    "00-development_guide.html": "notebooks/development-guide.html",
    "10-rainflow_counting.html": "notebooks/rainflow-counting.html",
    "11-cycle_count_aggregation.html": "notebooks/cycle-count-aggregation.html",
    "20-sn_curves_and_miner_damage.html": "notebooks/sn-curves-and-miner-damage.html",
    "21-mean_stress_and_equivalent_loads.html": "notebooks/mean-stress-and-equivalent-loads.html",
    "22-nonlinear_damage.html": "notebooks/nonlinear-damage.html",
    "31-plate_stress_intensity.html": "notebooks/plate-stress-intensity.html",
    "32-nasgro_growth_rate.html": "notebooks/nasgro-growth-rate.html",
    "33-ordered_crack_growth.html": "notebooks/crack-growth.html",
    "34-synthetic_signal_to_failure.html": "notebooks/synthetic-signal-to-failure.html",
    "35-through_crack_growth.html": "notebooks/through-crack-growth.html",
    "36-surface_crack_growth.html": "notebooks/surface-crack-growth.html",
    "38-afgrow_fac1_sif_history.html": "notebooks/afgrow-fac1-sif-history.html",
    "tutorials/10-tubular_stress_life.html": "notebooks/tutorials/tubular-stress-life.html",
    "tutorials/30-ordered_plate_crack_growth.html": "notebooks/tutorials/plate-crack-growth.html",
    "tutorials/41-afgrow_fac1_loaded_hole.html": "notebooks/tutorials/afgrow-fac1-loaded-hole.html",
    "tutorials/42-afgrow_blend_out_repair.html": "notebooks/tutorials/afgrow-blend-out-repair.html",
    "api/01-index.html": "api/index.html",
    "api/damage/crack_growth.html": "api/damage/crack-growth.html",
    "api/damage/ordered_crack_growth.html": "api/damage/crack-growth.html",
    "mcp/01-overview.html": "mcp/overview.html",
    "mcp/02-run-locally.html": "mcp/run-locally.html",
    "mcp/03-connect-hosted.html": "mcp/connect-hosted.html",
    "mcp/04-analyze-stress-history.html": "mcp/analyze-stress-history.html",
    "mcp/05-analyze-local-csv.html": "mcp/analyze-local-csv.html",
    "mcp/06-recover-lffd.html": "mcp/recover-lffd.html",
    "mcp/07-propagate-sc07.html": "mcp/propagate-sc07.html",
    "mcp/08-tool-reference.html": "mcp/tool-reference.html",
    "mcp/09-count-and-combine-cycles.html": "mcp/count-and-combine-cycles.html",
    "mcp/10-evaluate-and-plot-curves.html": "mcp/evaluate-and-plot-curves.html",
    "mcp/11-plot-geometries-and-growth.html": "mcp/plot-geometries-and-growth.html",
    "mcp/12-generate-and-analyze-data.html": "mcp/generate-and-analyze-data.html",
    "user/01-absolute-noob.html": "user/getting-started.html",
    "user/02-user-guide.html": "user/handbook.html",
    "user/additional/02-rainflow-and-residuals.html": "user/additional/rainflow-and-residuals.html",
    "user/additional/03-understand-ordered-crack-growth.html": "user/additional/crack-growth.html",
    "user/additional/relevant_guidelines.html": "user/additional/engineering-guidelines.html",
    "user/examples/01-sn-curves.html": "user/examples/sn-curves.html",
    "user/examples/02-crack-growth-curves.html": "user/examples/crack-growth-curves.html",
    "user/examples/03-count-stress-cycles.html": "user/examples/count-stress-cycles.html",
    "user/examples/04-combine-cycle-counts.html": "user/examples/combine-cycle-counts.html",
    "user/examples/05-correct-for-mean-stress.html": "user/examples/correct-for-mean-stress.html",
    "user/examples/06-stress-life-damage.html": "user/examples/stress-life-damage.html",
    "user/examples/07-ordered-crack-growth.html": "user/examples/crack-growth-analysis.html",
    "user/examples/08-example-notebooks.html": "user/notebooks.html",
    "user/guide/crack-propagation/ordered-growth/examples.html": "user/guide/crack-propagation/analysis/examples.html",
    "user/guide/crack-propagation/ordered-growth/index.html": "user/guide/crack-propagation/analysis/index.html",
}
EXAMPLE_MOVES = {
    "02-sn_curve": "01-sn-curves",
    "03-cg_curve": "02-crack-growth-curves",
    "04-cycle_counting": "03-count-stress-cycles",
    "05-cycle_count_sum": "04-combine-cycle-counts",
    "06-mean_stress": "05-correct-for-mean-stress",
    "07-damage": "06-stress-life-damage",
    "08-ordered-crack-growth": "07-ordered-crack-growth",
}
MCP_MOVES = {
    "mcp/06-tool-reference.html": "mcp/tool-reference.html",
    "user/mcp.html": "mcp/overview.html",
    "user/examples/mcp-hosted.html": "mcp/analyze-stress-history.html",
    "user/examples/mcp-fatigue.html": "mcp/analyze-local-csv.html",
}
ARCHIVED_NOTEBOOKS = (
    "30-legacy_paris_growth.html",
    "37-afgrow_merc3_growth_sensitivity.html",
    "tutorials/20-pipe_paris_growth.html",
    "tutorials/40-afgrow_merc3_longeron.html",
)
MOVED_FRAGMENTS = {
    "api/damage/crack_growth.html": {
        "crack_growth": ("api/damage/crack-growth.html", "crack-growth"),
        "py_fatigue.damage.crack_growth": (
            "api/damage/crack-growth.html",
            "crack-growth",
        ),
    },
    "api/damage/ordered_crack_growth.html": {
        f"py_fatigue.crack_growth.NasgroCurve{suffix}": (
            "api/material/crack_growth_curve.html",
            f"py_fatigue.material.crack_growth_curve.NasgroCurve{suffix}",
        )
        for suffix in ("", "-functions", ".get_growth_rate", ".plot")
    },
    "user/mcp.html": {
        "connect-codex": ("mcp/run-locally.html", "connect-a-stdio-client"),
        **{
            anchor: ("mcp/tool-reference.html", anchor)
            for anchor in (
                "count-cycles",
                "calculate-miner-damage",
                "simulate-ordered-crack-growth",
                "use-local-csv-files",
            )
        },
    },
    "user/examples/mcp-hosted.html": {
        anchor: ("mcp/connect-hosted.html", anchor)
        for anchor in (
            "load-your-token",
            "connect-your-client",
            "codex-cli",
            "claude-code",
        )
    },
}


def version_key(version: str) -> tuple[int, int, int, bool, int]:
    """Sort numeric versions with each final release above its candidates."""
    match = VERSION.fullmatch(version)
    if match is None:
        raise ValueError(f"Invalid docs version: {version}")
    major, minor, patch, candidate = match.groups()
    return (
        int(major),
        int(minor),
        int(patch),
        candidate is None,
        int(candidate or 0),
    )


def add_version_picker(site: Path) -> None:
    """Add the shared picker to Zensical and Sphinx pages."""
    for page in site.rglob("*.html"):
        content = page.read_bytes()
        if b'id="docs-versions"' in content:
            continue
        if not any(
            marker in content
            for marker in (
                b'class="md-header__inner',
                b'class="bd-header__inner',
            )
        ):
            continue
        relative = os.path.relpath(site / PICKER, page.parent)
        script = f'<script id="docs-versions" src="{relative}" defer></script>'
        page.write_bytes(
            content.replace(b"</body>", script.encode() + b"\n</body>", 1)
        )


def add_doc_redirects(root: Path, *, archive: Path | None = None) -> None:
    """Preserve moved pages, deep links, and available archived notebooks."""
    moves = {
        **PAGE_MOVES,
        "user/additional/01-index.html": "user/handbook.html",
        "user/examples/01-notebook_setup.html": "user/notebooks.html",
        **{
            f"user/examples/{old}.html": PAGE_MOVES[f"user/examples/{new}.html"]
            for old, new in EXAMPLE_MOVES.items()
        },
        **MCP_MOVES,
    }
    targets = {old: root / new for old, new in moves.items()}
    if archive is not None:
        targets.update({name: archive / name for name in ARCHIVED_NOTEBOOKS})
    for old, target in targets.items():
        alias = root / old
        if alias.exists() or not target.is_file():
            continue
        relative = os.path.relpath(target, alias.parent)
        fragments = {
            f"#{old_anchor}": [
                os.path.relpath(root / page, alias.parent),
                f"#{anchor}",
            ]
            for old_anchor, (page, anchor) in MOVED_FRAGMENTS.get(
                old, {}
            ).items()
        }
        href = escape(relative, quote=True)
        alias.parent.mkdir(parents=True, exist_ok=True)
        alias.write_text(
            '<!doctype html>\n<html lang="en"><meta charset="utf-8">\n'
            '<meta name="robots" content="noindex"><title>Page moved</title>\n'
            f'<p>This page moved. <a href="{href}">Open the new page</a>.</p>\n'
            f"<script>const links = {json.dumps(fragments)};\n"
            "const [path, anchor] = links[location.hash] ?? "
            f"[{json.dumps(relative)}, location.hash];\n"
            "location.replace(path + location.search + anchor);</script>\n"
            "</html>\n",
            encoding="utf-8",
        )


def assemble_site(
    published: Path, build: Path, site: Path, version: str, *, stable: bool
) -> None:
    """Replace one version, optionally mirror it at the root, and index both."""
    key = version_key(version)
    if stable and not key[3]:
        raise ValueError("A release candidate cannot become the stable docs.")
    if not (build / "index.html").is_file():
        raise ValueError(f"Missing build homepage in {build}")

    entries = list(published.iterdir())
    catalog = published / "versions.json"
    stable_version = (
        json.loads(catalog.read_text())["stable"] if catalog.is_file() else None
    )
    site.mkdir()

    for entry in entries:
        if entry.name in {".git", version, "versions.json"}:
            continue
        if stable and entry.name not in {".nojekyll", "CNAME"}:
            if VERSION.fullmatch(entry.name) is None:
                continue
        destination = site / entry.name
        if entry.is_dir():
            shutil.copytree(entry, destination)
        else:
            shutil.copy2(entry, destination)

    shutil.copytree(build, site / version)
    archive = site / "3.0.0"
    add_doc_redirects(site / version, archive=archive)
    if stable:
        shutil.copytree(build, site, dirs_exist_ok=True)
        add_doc_redirects(site, archive=archive)
        stable_version = version

    versions = sorted(
        (
            entry.name
            for entry in site.iterdir()
            if VERSION.fullmatch(entry.name)
            and (entry / "index.html").is_file()
        ),
        key=version_key,
        reverse=True,
    )
    (site / "versions.json").write_text(
        json.dumps({"stable": stable_version, "versions": versions}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    picker = (
        Path(__file__).resolve().parents[1] / "docs" / "_static" / "js" / PICKER
    )
    shutil.copy2(picker, site / PICKER)
    add_version_picker(site)


def main() -> None:
    """Read deployment paths and the version from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("published", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("site", type=Path)
    parser.add_argument("version")
    parser.add_argument("--stable", action="store_true")
    args = parser.parse_args()
    assemble_site(
        args.published, args.build, args.site, args.version, stable=args.stable
    )


if __name__ == "__main__":
    main()
