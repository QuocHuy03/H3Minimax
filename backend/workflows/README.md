# ComfyUI workflows for the H3 UI

The backend loads a workflow from here, patches a few node fields with the UI's
params, queues it on ComfyUI and downloads the result.

## Generate them (the normal way)

```powershell
cd E:\H3Minimax\backend
python -m app.tpl2api t2v i2v
```

`app.tpl2api` does what clicking "Save (API Format)" in the ComfyUI web UI would do,
headlessly:

1. downloads the official template from `Comfy-Org/workflow_templates`
   (`video_minimax_h3_t2v`, `..._i2v`, `..._r2v`, `..._multiframe_reference`) and
   caches it under `templates/`;
2. asks your ComfyUI (`COMFY_URL`) for `/object_info`, because only the server knows
   each node class's real input order — that is what maps a template's positional
   `widgets_values` back onto input *names*;
3. expands the template's subgraph into a flat API graph;
4. **turns the turbo LoRA on** (the templates ship with it switched off, which quietly
   routes around the 8-step LoRA and leaves the sampler on the slow path), folds the
   helper nodes behind it, and resolves the seconds→frames expression;
5. adds a second `LoadImage` for `last_frame`, since the checkpoint is an fl2va build
   and the UI offers both frames;
6. prunes everything that can no longer reach the output node, renumbers, validates;
7. writes `<mode>.json` and merges `<mode>` into `mapping.json`.

It fails with a readable error instead of guessing. `--refresh` re-pulls the cached
template; `--no-turbo` keeps the template's 20-step path.

Add modes the same way — `python -m app.tpl2api r2v` writes `r2v.json`.

## Or bring your own

Export your graph from ComfyUI (Settings → Dev mode → **Save (API Format)**) as
`t2v.json` / `i2v.json` (or one `workflow.json` for both), and write `mapping.json`
yourself. `mapping.example.json` is a filled-in skeleton.

Each node in an API export looks like
`"<id>": { "class_type": ..., "inputs": {...}, "_meta": {"title": ...} }`.

### mapping.json

```jsonc
{
  "i2v": {
    "set": [ { "node": "13", "field": "prompt", "value": "$prompt" } ],
    "images": [ { "node": "16", "field": "image", "from": "first", "prune_if_missing": true } ],
    "output_node": "17"
  }
}
```

- Target a node by **id** (`"node": "13"`) or by **title** (`"title": "H3 Sampler"`);
  titles survive renumbering.
- Placeholders in `value`: `$prompt` `$seed` `$steps` `$num_frames` `$width` `$height`.
  A non-`$` value is set literally. Leave a field out to keep the graph's own value.
- `images[].from` is `"first"` or `"last"`. The backend uploads the file to ComfyUI and
  writes the uploaded name into that input.
- `images[].prune_if_missing` deletes the loader (and the inputs pointing at it) when
  the job sends no image for that slot — otherwise ComfyUI would fail on a filename
  nobody uploaded. Only use it on optional inputs; `first_frame` / `last_frame` are.
- `output_node` is your video saver. Optional: without it the backend scans all outputs
  and takes the first video.

A mapping entry targeting an input that is fed by a *link* cannot work — the backend
can only write a value into a plain field. `tpl2api` is what detaches those links.
