# PetMaker – developer notes

Python 3.12 · PySide6 (Qt 6) · Pillow + NumPy · onnxruntime (CPU) · PyInstaller · Inno Setup 6.
Windows 10/11 x64 only. Fully offline: no network code anywhere.

## Run from source

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe main.py            # or run.bat
.venv\Scripts\python.exe main.py --debug    # also logs to the console
```

`main.py [picture] [--background] [--new] [--selftest REPORT] [--debug]`. A
second launch hands its request to the running copy (single instance, per user).
Data lives in `%APPDATA%\PetMaker` (`pets\`, `settings.json`, `logs\`). Set
`PETMAKER_HOME` to use another folder (the tests and tools do).

The background-removal model `assets\models\u2netp.onnx` (4.36 MB, Apache-2.0,
U²-Net "u2netp" as exported by the rembg project, md5
`8e83ca70e441ab06c318d82300c84806`) is part of the repository; the app never
downloads anything.

## Build

```powershell
.\build.bat
```

Runs the tests, gathers licence texts into `build\licenses`, builds with
PyInstaller (`packaging\petmaker.spec`: `dist\PetMaker\` folder app +
`dist\PetMaker-Portable.exe`), starts each built exe with `--selftest` (headless:
loads the model, cuts out two synthetic pictures, renders, saves a pet), then
compiles `dist\PetMaker-Setup-<version>.exe` with Inno Setup 6
(`winget install JRSoftware.InnoSetup` if missing). The version comes from
`appinfo.py`. Takes about 4–6 minutes.

## Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests             # all, ~50 s
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_ui.py"
```

Every test module starts with `import _env`: offscreen Qt, a throwaway
`PETMAKER_HOME`, never the registry (`autostart` is tested against a fake
`winreg`), never real windows on the desktop.

Live checks on the real desktop (short, throwaway data folder, no registry):

| Tool | What it checks |
|---|---|
| `tools\live_pet.py` | click-through with `WindowFromPoint`, CPU while resting/playing, screenshots of landing, jump, bubble, sleep, spin, drag |
| `tools\live_app.py` | the whole app: wizard → pet → My Pets → Settings, real screen captures, timings |
| `tools\preview_cutouts.py` | contact sheet + report of every sample's cut-out (`samples\out\`) |

Regenerate assets: `tools\make_samples.py` (test pictures, all drawn by code),
`tools\make_icons.py` (app icon), `tools\make_sounds.py` (soft synthesised sounds).

## Layout

```
main.py            entry: logging, single instance, theme, model warm-up -> ui.app.PetMakerApp
selftest.py        headless check of a built app
appinfo.py         name, version, FriendlyError (the only kind of problem shown to people)
imaging/           loader (safe decoding), cutout (routes + clean-up), model (u2netp), anchor (feet),
                   pixelate, regions (connected components in numpy), convert (PIL <-> Qt)
engine/            controller (pure state machine), personality, motion (easing/spring/pendulum),
                   particles, renderer, pet_window, overlay, manager, winapi
storage/           paths, settings, library (pets on disk), petfile (.pet zip), autostart, logs
ui/                app (conductor), wizard + pages, editor (Keep/Erase), library_window,
                   settings, tray, widgets, theme
docs/ARCHITECTURE.md   the module contracts, plus "Deviations"
```

## How the tricky parts work

- **Cut-out** (`imaging/cutout.py`) picks a route: existing transparency →
  plain background (flood fill from the border with an adaptive tolerance that
  refuses widenings that leak far, then edge colour de-contamination) → AI mask
  (u2netp, soft threshold, keep the main subject, drop specks, fill tiny
  holes). It always finishes by zeroing alpha below 24, and grades itself
  (`looks_ok`, `problem`); a bad grade opens the touch-up brush.
- **Click-through** needs no mask: a `WA_TranslucentBackground` frameless
  window is a layered window, which Windows hit-tests per pixel (alpha 0 lets
  clicks through). The pet window draws only the character, edge alpha below 8
  is cleared after scaling, and effects/speech bubbles live in a separate
  input-transparent overlay window.
- **Pixel-art look** (the default): each art pixel is 2, 3 or 4 screen pixels
  (Fine/Normal/Chunky, `storage.library.PIXEL_DETAIL`), so the art has
  `pixel_rows(size, detail)` rows: 56 for a medium pet in fine detail, 80 for
  a large one. `imaging/pixelate.py` makes that sprite (16–32 colours, more
  for finer art) with a dark outline; `engine/frames.py` builds every move
  from it by moving whole pixels (the head above the "neck" row rides on the
  body undistorted; the body squashes by whole rows; lean, hop, twirl; eyes
  found as dark spots inside a lighter face blink and close for sleep). The
  renderer then only picks the frame for `pose.state`/`pose.t` and scales it
  by a whole number. Frames are cached, so resizing never rebuilds them.
- **Animation** is procedural: `engine/controller.py` is a pure state machine
  (no Qt) driven by a clock, which makes it fully unit-testable. It outputs a
  pose (scale about the feet, rotation, flip, offset, dim, plus the state's
  name and age) that the renderer applies to the picture in the smooth look,
  or uses to pick a frame in the pixel-art look. The timer runs at about 30 FPS while moving
  and 5 FPS while breathing. The resting window is kept tight because Windows
  copies the whole layered window on every frame.
- **Fullscreen**: every 1.5 s the manager asks `winapi.fullscreen_monitor()`.
  That reports a foreground window from another process that covers its whole
  monitor without being a normal maximised window, or Windows saying a D3D
  game or a presentation is running. Pets whose window is on that monitor (by
  device name, `winapi.window_monitor`) are hidden and paused.
- **Positions** are stored as the feet point in Qt's logical coordinates, plus
  the screen name. A position that's on no screen any more snaps to the
  nearest screen's floor.

## Conventions

Type hints everywhere, `log = logging.getLogger(__name__)`, no `print` in app
code, no absolute paths (use `storage.paths`). Anything a person sees is plain,
warm English with no jargon, raised as `FriendlyError`. Everything else is
logged and handled gracefully; one broken pet or file never stops startup.

## Ideas for version 2

1. **Moving parts from one picture**: split the character into a few layers
   (head, body, arms/legs) with the cut-out mask plus a simple skeleton, then
   animate them with 2D bones, so arms wave and feet step.
2. **Sprite-sheet moods**: the pet format already has `sheets/<mood>.png`
   slots (and `.pet` files carry them). Add an import page and let the
   renderer play frames for walk/sleep/react instead of transforms.
3. **Pets that use windows**: walk along the tops of open windows, sit on the
   title bar, peek from behind the edge of the screen.
4. **Microsoft Store (MSIX) release**: no SmartScreen warning, automatic
   updates, a proper notification name, and signing is handled by the Store.
5. **Pets that notice each other**: when two pets meet they turn to face each
   other, share a heart, or nap together.

## Licences

PetMaker's dependencies are LGPL-3.0 (Qt/PySide6, shipped unmodified as
separate DLLs), PSF, BSD, MIT and Apache-2.0. The texts are collected into the
app's `licenses\` folder at build time (`packaging\collect_licenses.py`).
