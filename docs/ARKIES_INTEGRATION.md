# ARKIES Animation Studio <-> AVEE integration

AVEE is an **independent module**. It does not edit, overwrite or rebuild the ARKIES renderer,
projects, baseline or QA files. The integration lives in `arkies_integration.py`.

## Target workflow

```
ARKIES low-resolution render (tools/render_studio.py)
  -> AVEE analysis (analyzer.py)
  -> restoration -> AI super-resolution -> temporal refinement -> anime refinement -> finishing
  -> quality verification (quality_control.py)
  -> final 1080p / 1440p / 4K export with Telugu audio and subtitles preserved
```

## Interface

`ARKIESIntegration(repo_path)`:

| Method | Purpose |
|---|---|
| `available()` | `True` when `tools/render_studio.py` exists in the repo |
| `projects()` | Lists `projects/*.json` with id, fps, frames, cuts |
| `renders()` | Lists `renders/**/*.mp4` |
| `subtitle_files(project)` | Finds `production/<project>.srt`, `.ass`, `.vtt` |
| `info()` | Repo summary and entry points (JSON) |
| `render_command(project, start, end, width, fps, name, out_dir, chunk)` | Builds the ARKIES low-res render command (`--start/--end` are 48 Hz timeline ticks) |
| `render_output_path(project, name)` | Path of the ARKIES render (`renders/<name>.mp4`) |
| `run_render(cmd)` | Runs the ARKIES renderer (needs the ARKIES runtime: Playwright + Chromium + FFmpeg) |
| `avee_settings(input, project, mode, res, output, extra)` | `Settings` for an ARKIES render: profile `arkies_anime`, `subtitle_protect=True`, audio kept, Telugu subtitle files attached, `subtitle_lang="te"` |
| `build_job(...)` | Same as a plain settings dict for the web API or `batch --queue` |
| `enhance(...)` | Runs the AVEE engine and returns the result dict |

## CLI

```bash
# Inspect the ARKIES repo
python main.py arkies info --repo /path/to/ARKIES-Animation-Studio

# Print the ARKIES low-res render command + the AVEE job for one shot
python main.py arkies job --repo /path/to/ARKIES --project E001 \
    --start 0 --end 2880 --width 960 --fps 24 --mode fast --res 1080p

# Render one shot with ARKIES, then enhance it (needs Playwright/Chromium for the render step)
python main.py arkies shot --repo /path/to/ARKIES --project E001 \
    --start 0 --end 288 --width 540 --fps 24 --mode fast --res 1080p --run-render

# Enhance an existing ARKIES low-res render (Telugu SRT from production/ is attached automatically)
python main.py arkies enhance --input /path/to/ARKIES/renders/E001_540p.mp4 \
    --repo /path/to/ARKIES --project E001 --mode balanced --res 1080p

# Whole episode: render in chunks / low-res, then enhance
python main.py arkies episode --repo /path/to/ARKIES --project E001 \
    --input /path/to/ARKIES/renders/E001_lowres.mp4 --mode ultra --res 1080p
```

Notes:
- `--start`/`--end` are ARKIES timeline ticks at 48 Hz. `--width` is the ARKIES render width
  (for example 540 for a 540p vertical render, 960 for 540p horizontal).
- Without `--repo`, `arkies enhance` still works: it uses profile `arkies_anime` and no
  auto-attached subtitles (pass `--subtitle` to the normal `enhance` command instead).
- For shot-by-shot processing use the normal CLI with `-o` per shot, or `batch --queue` with
  the dicts from `build_job`.

## Tested here

- `ARKIESIntegration` against the cloned ARKIES repository (`/tmp/arkies_ref`): `info()`,
  `render_command()`, `render_output_path()`, `subtitle_files()` (`production/E001.srt` found),
  `avee_settings()` / `build_job()` (profile `arkies_anime`, `subtitle_lang=te`,
  `subtitle_protect=True`). See `tests/test_avee.py::TestIntegration`.
- AVEE enhancement of real ARKIES renders: `Nirbala_Opening_60s.mp4` (360p) and
  `BENCH15_Cinematic_L4.mp4` (1080p, used as the native reference).

## Not tested here

- `arkies shot/episode --run-render`: `tools/render_studio.py` needs Playwright and Chromium,
  which are not installed in this container. Run it on the ARKIES workstation.
- The `production/E001.srt` attach path inside a full `arkies enhance --repo ...` run (unit
  tested; the full clip test used an explicit sliced SRT for the short clip window).
