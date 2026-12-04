# Figment

Prompt or picture to textured 3D model, driven by the ComfyUI already running on this PC.
Figment never downloads models: each step is a workflow file, and anything ComfyUI lacks is reported in the header.

## Run

Start ComfyUI on Windows (port 8188), then from this folder:

    docker compose up -d --build

Set the login (first time, or if you forget it), then open http://127.0.0.1:8765:

    docker exec -it figment python -m figment.account

Nothing can be reached until a login is set. Change the password or sign out under **Account**. It restarts with Docker Desktop. Code changes need the same command again;
workflow files only need `docker compose restart`. `data/` stays on the PC, outside the container.

Without Docker: `uv run python -m figment` (and `uv run python -m figment.account`). Tests: `uv run pytest`.
Settings: `COMFYUI_URL`, `FIGMENT_HOST`, `FIGMENT_HOSTS` (extra names, for a reverse proxy), `FIGMENT_TRUST_PROXY` (only behind a proxy), `FIGMENT_PORT`, `FIGMENT_DATA`.

Behind a reverse proxy: copy `compose.override.example.yaml` to `compose.override.yaml` (git-ignored) and edit it.

## Layout

- `workflows/*.json`: ComfyUI API graphs. `"$name"` is filled by the app; a node with `"_if": "name"` is dropped when
  that parameter is empty. A new `"stage": "generate"` file appears in the model list on restart. Other stages are
  picked by id in `pipeline.py`.
- `figment/pipeline.py`: the operations. `colour.py`: takes the painted light and shadow out of the source picture
  (Pixal3D's own texture is nearly free of it) and puts the picture's colours and detail back onto the model.
- `figment/printing.py`: GLB to STL in mm, optional base, and the thin-part check. `fixes.py`: thicken and fill.
- `figment/static/lighting.js`: lighting panel and presets; `viewer.js` draws them.
- `data/`: projects, pictures, models and print files. `<model>.native.png` is the model's texture as Pixal3D made it,
  so later sharpening can remove lighting too.

Pictures pass through ComfyUI's temp folder. ComfyUI also keeps a copy of each GLB in `output/figment`.
The login's hash and sessions are in `data/auth.json`.
