# Install and run locally { #2-install-and-run-locally }

Use a local MCP client that can launch a stdio subprocess. This setup
can read CSV inputs and export full results on your machine.

## Install from PyPI

Use the command below once the release candidate is available on PyPI.
For a preview before publication, [run from a checkout](#run-from-a-checkout).

Install the companion package from PyPI with uv. If uv asks you to add its
tool directory to `PATH`, run `uv tool update-shell` and open a new shell.

```sh
uv tool install --with py-fatigue==3.1.0rc2 py-fatigue-mcp==0.3.0rc1
```

## Connect a stdio client

Set the transport to stdio and use the absolute path returned by
`command -v py-fatigue-mcp` as the launch command. In Codex, register
the executable like this.

```sh
codex mcp add py-fatigue -- "$(command -v py-fatigue-mcp)"
```

Check tool discovery in your client. In a new Codex session, use `/mcp`.
MCP 0.3.0rc1 requires Py-Fatigue 3.1.0rc2 or later. It adds
TC03, SC02, SC04, and SC06, supports both SC05 wall locations in
axial tension, and accepts Paris, Walker, piecewise Paris, and NASGRO
inputs. Use the [tool reference](tool-reference.md) for the full list.

### Zed

After installing the package, run `command -v py-fatigue-mcp` to get
the executable's absolute path. In Zed, open **Settings → AI → MCP Servers**
and choose **Add Server → Add Local Server**. Name it `py-fatigue` and
enter that path as the command.

You can also run `zed: open settings file` from the Command Palette and
merge this entry into your existing `context_servers` settings.

```json
{
  "context_servers": {
    "py-fatigue": {
      "command": "/absolute/path/to/py-fatigue-mcp",
      "args": [],
      "env": {}
    }
  }
}
```

To enable local CSV access, add `PY_FATIGUE_MCP_INPUT_DIR` and
`PY_FATIGUE_MCP_OUTPUT_DIR` under `env`, with the absolute paths to your
existing directories. Check for the active indicator beside the server
in **Settings → AI → MCP Servers**, then open the Agent Panel and try
the [stress-history example](analyze-stress-history.md). Mention
`py-fatigue` by name in the prompt.
[Zed MCP setup](https://zed.dev/docs/ai/mcp#as-custom-servers)

## Run from a checkout

Use this setup to try tools from a development branch. Clone the
repository and use its absolute path in the
command below. Building the Python library from the checkout requires Rust.

```sh
uv run --project /absolute/path/to/py_fatigue/extensions/py-fatigue-mcp py-fatigue-mcp
```

For a stdio client, set the executable to `uv` and pass the command after
`uv` as its arguments. Use the absolute path to `uv` if the client uses
a different `PATH` than your shell.

## Configure CSV directories

To enable CSV access when registering the server, create the input and output
directories and use this command. Choose an input directory containing files
you want the client to be able to read.

```sh
codex mcp add py-fatigue \
  --env "PY_FATIGUE_MCP_INPUT_DIR=/absolute/path/to/input" \
  --env "PY_FATIGUE_MCP_OUTPUT_DIR=/absolute/path/to/output" \
  -- "$(command -v py-fatigue-mcp)"
```

Other MCP clients can set the same environment variables when launching the
server. Inline analyses work with both settings omitted.

Try the [inline stress history](analyze-stress-history.md) or the
[CSV analysis and export](analyze-local-csv.md).
