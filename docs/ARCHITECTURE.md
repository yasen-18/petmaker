# PetMaker – architecture contract

This is the shared blueprint. Every module is built against it. If you must
deviate, keep the public names/signatures below working and note the change
at the bottom of this file under "Deviations".

Project root (all imports are relative to it, it is on `sys.path`):
the project folder (never hard-code its path in code).
Python: `.venv\Scripts\python.exe` (3.12, PySide6 6.12, numpy 2.5, Pillow 13,
onnxruntime 1.32). No other runtime dependencies may be added.

```
main.py                 entry point (single instance, logging, tray, restore pets)
appinfo.py              APP_NAME, VERSION, FriendlyError
ui/                     theme, widgets, wizard pages, tray, library window, settings
engine/                 personality, motion, controller (pure), particles (pure),
                        renderer, pet_window, overlay, manager, winapi (Qt / Win32)
imaging/                loader, model, cutout, anchor, pixelate, convert
storage/                paths, settings, library, petfile, autostart, logs
assets/                 models/u2netp.onnx (+ licence), icons/, sounds/
tools/                  dev scripts (sample images, icons, sounds, live-test drivers)
samples/                generated test images (no copyrighted characters)
tests/                  unittest suites (offscreen)
packaging/              PyInstaller spec, Inno Setup script, version info
build.bat               one-click build: tests -> exe (onedir + portable onefile) -> Setup.exe
```

## Conventions (all modules)

- `from __future__ import annotations`, type hints on every public function.
- `log = logging.getLogger(__name__)`; never `print` in app code.
- Comments only where non-obvious, especially the Windows parts (click-through,
  always-on-top flags, fullscreen detection). No essay comments.
- No absolute paths: use `storage.paths`.
- User-facing failures raise `appinfo.FriendlyError(message)`; `message` is
  plain, warm English for a non-technical user. Never show a traceback.
  Everything else that can fail on bad input (files, images, JSON) is caught,
  logged, and degrades gracefully. One bad pet/file must never stop startup.
- No network access anywhere. No telemetry. No admin rights.
- Tests: `unittest`, run from the project root with
  `.venv\Scripts\python.exe -m unittest discover -s tests`. Every test module
  starts with `import _env` (tests/_env.py: puts the root on sys.path, sets
  `QT_QPA_PLATFORM=offscreen` and a temp `PETMAKER_HOME`, offers `qapp()` and
  `SAMPLES`). Tests must not open real windows on the desktop, must not touch
  `%APPDATA%`, the registry, or the network. Keep the whole suite fast (< 60 s).
- Performance budget (this PC: Ryzen 5 7535HS): cutting out a 2048 px picture
  <= 1.5 s end to end; u2netp inference ~0.25 s. No scipy/OpenCV: use numpy,
  Pillow's C filters, and imaging/regions.py for connected components.
- Windowed exe: `sys.stdout`/`sys.stderr` are None there; main.py replaces them
  with a null writer before anything else, so no library can crash on print.
- Agents/helpers: never launch visible windows on the real desktop (the user
  is using it); use the offscreen platform and `QWidget.grab()` screenshots.

## appinfo.py
```python
APP_NAME = "PetMaker"; VERSION = "1.0.0"; PUBLISHER = "PetMaker"
class FriendlyError(Exception):
    def __init__(self, message: str, detail: str | None = None): ...
    message: str      # shown to the user
    detail: str|None  # logged only
```

## storage

### storage/paths.py (written; use it, don't change its API)
`data_dir()` (%APPDATA%\PetMaker, or `PETMAKER_HOME`), `pets_dir()`, `logs_dir()`,
`log_file()`, `settings_file()`, `bundle_dir()` (PyInstaller `_MEIPASS` or project
root), `resource(*parts)` (= bundle_dir()/"assets"/...), `model_file()`,
`is_frozen()`, `launch_command(args)` (exe when frozen, else pythonw + main.py).

### storage/settings.py
```python
DEFAULT_LINES: list[str]          # gentle speech-bubble lines
@dataclass
class AppSettings:
    start_with_windows: bool = False
    always_on_top: bool = True
    quiet_mode: bool = False        # breathing only, no wandering
    fullscreen_friendly: bool = True
    speech_bubbles: bool = False
    bubble_lines: list[str] = field(default_factory=lambda: list(DEFAULT_LINES))
    sounds: bool = False
    welcomed: bool = False          # first-run tray hint shown
def load_settings() -> AppSettings  # never raises; corrupt file -> renamed *.bad.json, defaults
def save_settings(s: AppSettings) -> bool   # atomic (tmp + os.replace); never raises
```

### storage/library.py
```python
PERSONALITIES = ("calm", "playful", "sleepy", "curious")
SIZES = {"tiny": 56, "small": 80, "medium": 112, "large": 160}   # on-screen character height, logical px
PIXEL_GRIDS = {"chunky": 24, "classic": 32, "fine": 48}           # art-pixel height in pixel-art look
@dataclass
class PetRecord:
    id: str; name: str
    personality: str = "calm"; size: str = "medium"
    pixel_art: bool = False; pixel_grid: int = 32
    faces_left: bool = False         # the picture looks left (so "facing right" = mirrored)
    running: bool = True             # shown on the desktop
    position: dict | None = None     # {"x": float, "y": float, "screen": str}: feet point, global logical px
    created: str = ""                # ISO time
    sheets: dict = {}                # advanced: mood -> {"file": "sheets/<mood>.png", "frames": int, "fps": float}
    folder: Path                     # not serialised
class PetLibrary:
    def __init__(self, root: Path | None = None)   # default paths.pets_dir()
    def list(self) -> list[PetRecord]               # sorted by created; skips+logs broken pets
    def get(self, pet_id: str) -> PetRecord | None
    def create(self, name: str, cutout: Image.Image, source: Image.Image | None = None, **fields) -> PetRecord
    def save(self, rec: PetRecord) -> bool          # atomic pet.json
    def load_cutout(self, rec) -> Image.Image | None
    def load_source(self, rec) -> Image.Image | None
    def update_cutout(self, rec, cutout: Image.Image) -> bool   # also refreshes thumb.png
    def delete(self, pet_id: str) -> bool
    def unique_name(self, wanted: str) -> str
```
Pet folder `pets/<id>/`: `pet.json`, `cutout.png` (RGBA, trimmed, longest side
<= 1024), `source.png` (the loaded picture, <= 2048, for re-editing),
`thumb.png` (128x128, transparent), optional `sheets/<mood>.png`.
`pet.json` = the PetRecord fields minus `folder`, plus `"format": 1`.
Unknown/invalid fields fall back to defaults field by field.

### storage/petfile.py
`export_pet(lib, pet_id, dest: Path) -> None` and
`import_pet(lib, src: Path) -> PetRecord` for `.pet` files (a zip with
`pet.json`, `cutout.png`, `thumb.png`, `sheets/*.png`). Import is hostile-input
safe: size caps (file <= 50 MB, uncompressed <= 150 MB, <= 64 entries),
whitelisted names only, no paths/`..`, every PNG decoded and size-checked,
JSON validated, new id assigned, name de-duplicated. Failures -> FriendlyError.

### storage/autostart.py
`is_enabled() -> bool`, `set_enabled(on: bool) -> bool` (HKCU\...\Run, value
"PetMaker" = `paths.launch_command(["--background"])`). Never raises.

### storage/logs.py
`setup_logging(debug: bool = False)` (rotating file in logs_dir, 1 MB x 3),
`install_crash_handlers()` (sys/threading excepthook + Qt message handler ->
log; never show tracebacks), `support_info(extra: dict | None = None) -> str`
(version, Windows build, Python/Qt/onnxruntime versions, frozen?, screens +
DPI, settings summary, pet count, last ~80 log lines with the user's home
folder replaced by `%USERPROFILE%`).

## imaging (PIL + numpy; no Qt except convert.py)

### imaging/regions.py (numpy only)
Fast connected components without scipy: label runs per row (numpy), then
union-find over runs in Python (runs << pixels), 4- or 8-connectivity.
```python
@dataclass
class Region:
    label: int; area: int
    bbox: tuple[int, int, int, int]   # x0, y0, x1, y1 inclusive
    touches_border: bool
def label(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, list[Region]]  # labels int32 (0 = off)
def keep_largest(mask, min_ratio: float = 0.15) -> np.ndarray   # largest + any >= min_ratio of it
def remove_specks(mask, min_area: int) -> np.ndarray
def fill_holes(mask, max_area: int | None = None) -> np.ndarray  # holes = off-regions not touching the border
def border_connected(mask) -> np.ndarray                         # on-pixels connected to the image edge
def dilate(mask, r: int = 1) -> np.ndarray; def erode(mask, r: int = 1) -> np.ndarray
```

### imaging/convert.py
`pil_to_qimage(img) -> QImage` (copy, RGBA8888), `qimage_to_pil(q) -> Image (RGBA)`.

### imaging/loader.py
```python
SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
MAX_SIDE = 2048           # working size cap
TINY_SIDE = 96            # longest side below this -> nearest-neighbour upscale + friendly note
@dataclass
class LoadedImage:
    image: Image.Image    # RGBA, EXIF-rotated, first frame, <= MAX_SIDE
    name: str
    original_size: tuple[int, int]
    downscaled: bool; upscaled: bool
    notes: list[str]      # friendly notes for the UI
def load_path(path: Path | str) -> LoadedImage          # FriendlyError on any problem
def load_bytes(data: bytes, name: str = "picture") -> LoadedImage
def load_qimage(img: QImage, name: str = "pasted picture") -> LoadedImage
```
Guards: unsupported/corrupt/empty files, decompression bombs (> 120 MP),
files > 200 MB, palette/LA/CMYK/16-bit modes, animated GIF/WebP (first frame).

### imaging/model.py
```python
class Segmenter:                       # u2netp via onnxruntime, CPU
    def __init__(self, model_path: Path)
    def load(self) -> bool             # lazy, thread-safe, logs failure
    @property
    def available(self) -> bool
    def predict(self, rgb: np.ndarray) -> np.ndarray   # HxWx3 uint8 -> HxW float32 0..1 (same size)
def get_segmenter() -> Segmenter       # process-wide singleton (paths.model_file())
def warm_up_async() -> None            # load in a daemon thread at app start
```
Pre-processing must match rembg's u2netp session: RGB resize to 320x320
(LANCZOS), divide by max, normalise mean (0.485,0.456,0.406) std
(0.229,0.224,0.225), NCHW float32; output 0, channel 0, min-max normalised,
resized back to the image size.

### imaging/cutout.py
```python
@dataclass
class CutoutResult:
    image: Image.Image        # RGBA, same size as input, background alpha = 0
    mask: np.ndarray          # HxW uint8 (the alpha)
    method: str               # "transparency" | "plain-background" | "ai" | "fallback"
    kept_fraction: float      # opaque (alpha >= 128) / all pixels
    looks_ok: bool
    problem: str | None       # None | "too-little" | "too-much" | "scattered"
def cut_out(img: Image.Image) -> CutoutResult
def apply_mask(img: Image.Image, mask: np.ndarray) -> Image.Image
def clean_alpha(img: Image.Image, floor: int = 24) -> Image.Image   # alpha < floor -> 0 (no invisible clickable dust)
```
Routing: existing transparency -> use it. Plain/near-uniform border -> flood
fill from the border (only background *connected to the edge* goes, so a white
face inside an outline survives) with edge colour de-contamination. Otherwise
-> AI mask (soft threshold, keep the main component(s), drop specks, fill tiny
holes). If the model is unavailable -> best-effort flood fill, method
"fallback". Always finish with `clean_alpha`. Quality check: < 3 % kept ->
"too-little", > 92 % -> "too-much", fragmented -> "scattered".

### imaging/anchor.py
```python
@dataclass
class Anchor:
    bbox: tuple[int, int, int, int]   # x0, y0, x1, y1 (inclusive) of alpha >= 128
    foot_x: float                     # centre of the opaque pixels in the bottom band
    foot_y: int                       # bottom opaque row
def find_anchor(img: Image.Image) -> Anchor          # ValueError if nothing opaque
def trim(img: Image.Image, pad: int = 2) -> Image.Image   # crop to visible pixels (+pad)
```

### imaging/pixelate.py
`pixelate(img, grid_height: int, colors: int = 24) -> Image.Image`: the small
art image (height = grid_height, nearest-neighbour friendly, hard alpha,
reduced palette). Display scaling (integer factor, nearest) happens in the renderer.

## engine

### engine/personality.py (pure)
```python
ACTIONS = ("stay", "look", "sit", "nap", "walk", "hop", "twirl")
@dataclass(frozen=True)
class Personality:
    key: str; title: str; blurb: str          # e.g. "calm", "Calm", "Mostly still, naps a lot"
    weights: dict[str, float]; cooldowns: dict[str, float]   # seconds
    idle_seconds: tuple[float, float]         # time between decisions
    sleep_after: float                        # seconds without interaction -> doze off
    nap_seconds: tuple[float, float]
    walk_speed: float                         # character heights per second
    look_radius: float                        # character widths: cursor this close -> face it
    breath_period: float; breath_amp: float   # seconds; fraction (0.01-0.03)
    hop_height: float                         # fraction of height
PERSONALITIES: dict[str, Personality]         # calm, playful, sleepy, curious
def get(key: str) -> Personality              # unknown -> calm
```

### engine/motion.py (pure)
Easing functions (`ease_in_out_sine`, `ease_out_cubic`, `ease_in_out_cubic`,
`ease_out_back`, `ease_out_elastic`, `smoothstep`), `Spring` (damped scalar
spring), `Pendulum` (damped, driven by pivot acceleration), `blend(a: Pose, b: Pose, t)`.
No linear motion anywhere visible.

### engine/controller.py (pure Python, no Qt; fully unit-testable)
```python
class S(Enum): IDLE, LOOK, WALK, HOP, SIT, SLEEP, REACT, SPECIAL, DRAG, FALL, LAND
@dataclass
class World:
    floor_y: float            # global logical y of the floor (bottom of available geometry)
    min_x: float; max_x: float  # allowed range for the feet x
    cursor: tuple[float, float] | None
@dataclass
class Pose:
    sx: float = 1.0; sy: float = 1.0   # scale about the feet (squash/stretch)
    rot: float = 0.0                   # degrees, clockwise, about the pivot
    dx: float = 0.0; dy: float = 0.0   # offset of the feet from their floor point (dy < 0 = up)
    flip: bool = False                 # mirrored relative to "facing right"
    dim: float = 0.0                   # 0..1 sleep darkening
    alpha: float = 1.0
    pivot: tuple[float, float] | None = None   # rotation pivot relative to the feet (px); None = feet
@dataclass
class Effect:
    kind: str                 # "heart" | "sparkle" | "z" | "question" | "dust"
    count: int = 1
@dataclass
class TickResult:
    pose: Pose
    foot: tuple[float, float] # feet point, global logical px
    fast: bool                # True -> 30 FPS, False -> ~5 FPS
    effects: list[Effect]
    sound: str | None         # "pop" | "land" | "hop" | "wake" | None
    say: str | None           # speech bubble request ("" = pick a line)
    settled: bool             # position became final -> persist it
class PetController:
    def __init__(self, width: float, height: float, personality: Personality, *,
                 foot: tuple[float, float], rng: random.Random | None = None, quiet: bool = False)
    state: S; facing: int (+1 right / -1 left); foot: tuple[float, float]
    sleeping: bool (property)
    def tick(self, now: float, world: World) -> TickResult
    def hover(self, inside: bool, now: float) -> None      # entering wakes a sleeper
    def click(self, now: float) -> None                   # REACT (or wake)
    def double_click(self, now: float) -> None            # SPECIAL
    def drag_begin(self, grab: tuple[float, float], now: float) -> None  # grab point rel. to feet
    def drag_to(self, cursor: tuple[float, float], now: float) -> None
    def drag_end(self, now: float) -> None                # -> FALL with release velocity
    def sleep_now(self, now: float) -> None; def wake(self, now: float) -> None
    def drop_in(self, world: World, now: float) -> None   # appear above the floor, fall, land
    def set_personality(self, p: Personality) -> None; def set_quiet(self, on: bool) -> None
    def resize(self, width: float, height: float) -> None
```
Behaviour: IDLE breathing (1-3 % squash anchored at the feet + tiny sway);
weighted choice with cooldowns (weight recovers over its cooldown); cursor
near -> face it (curious: from further, leans, sometimes walks toward it);
LOOK flips facing with an eased turn; WALK waddle (hop bounce + +/-5 deg rock,
faces travel direction) along the floor within [min_x, max_x]; SIT eased
squash + slower breathing; SLEEP tilt + dim + z effects, wakes on hover/click;
REACT jump with squash & stretch + hearts/sparkles; SPECIAL spin (sx through
-1) + happy bounce; DRAG pendulum about the grab point driven by cursor
acceleration; FALL gravity; LAND squash spring then settle. Quiet mode =
breathing only (no wandering/hops/naps; clicks give a tiny heart).

### engine/particles.py (pure)
`ParticleSystem.emit(kind, origin_xy, count, rng)`, `update(dt) -> bool`
(still active?), `particles` (list with x, y, size, alpha, rot, kind),
`needs_smooth` (True while non-"z" particles live).

### engine/renderer.py (Qt)
`PetSprite(cutout: Image, height_px, pixel_art, pixel_grid, dpr, faces_left)`:
pre-scaled QPixmap (Pillow LANCZOS, or pixelate + integer nearest upscale),
`width`, `height` (logical), `foot` (anchor in sprite px),
`paint(painter, feet_point: QPointF, pose: Pose)`. Shared by the pet window
and the wizard's live preview.

### engine/pose.py (written; shared by controller and window)
`S` (state enum), `World`, `Pose`, `Effect`, `TickResult` exactly as in the
controller section; engine.controller imports and re-exports them.

### engine/pet_window.py (Qt + Win32)
One frameless, translucent, always-on-top, Tool (no taskbar) window per pet.
Windows hit-tests layered windows per pixel: alpha-0 pixels are click-through
with **no mask** (verified on this machine), so only the character is drawn
here (alpha >= 1 catches the mouse, so nothing faint may be drawn around it).
Window big enough for every pose (rotation, jumps, dangling) but as tight as
possible; feet anchored at a fixed point near the bottom centre. Adaptive
timer: 33 ms while `fast`, 200 ms otherwise; stopped while hidden/paused.
The engine does not import storage: the manager maps records/settings to:
```python
@dataclass
class PetLook:
    name: str
    height_px: int                # on-screen character height, logical px
    pixel_art: bool = False
    pixel_grid: int = 32
    faces_left: bool = False      # the picture itself looks left
@dataclass
class EngineOptions:
    always_on_top: bool = True
    quiet_mode: bool = False
    sounds: bool = False
    speech_bubbles: bool = False
    bubble_lines: list[str] = field(default_factory=list)
class PetWindow(QWidget):
    settled = Signal(str, dict)         # pet_id, {"x", "y", "screen"} (feet, global logical px)
    menuRequested = Signal(str, QPoint) # pet_id, global pos (the manager shows the pet menu)
    def __init__(self, pet_id: str, cutout: Image.Image, look: PetLook,
                 personality: Personality, options: EngineOptions, *,
                 position: dict | None = None,
                 clock: Callable[[], float] | None = None,   # default time.monotonic
                 rng: random.Random | None = None)
    def start(self, drop_in: bool = True) -> None
    def stop(self) -> None                       # timer off, hidden; state kept
    def set_look(self, look: PetLook, cutout: Image.Image | None = None) -> None  # feet stay put
    def set_personality(self, p: Personality) -> None
    def set_options(self, options: EngineOptions) -> None  # re-applies window flags, keeps position
    def set_paused(self, paused: bool) -> None   # fullscreen-friendly: hide + stop / resume
    def sleep_now(self) -> None; def wake(self) -> None
    def feet_position(self) -> dict
    def tick_once(self) -> None                  # one frame using `clock` (tests drive a fake clock)
    @property
    def controller(self) -> PetController
```

### engine/overlay.py (Qt)
Per-pet `EffectsOverlay`: input-transparent (`WindowTransparentForInput`),
follows the pet, draws particles + speech bubble, hides itself when empty.

### engine/winapi.py (ctypes, safe no-ops elsewhere)
`fullscreen_monitor() -> str | None`: device name (e.g. `\\.\DISPLAY1`) of
the monitor where the *foreground* window covers the whole monitor and is not
a normal maximised captioned window (WS_CAPTION + IsZoomed) — important: this
user's taskbar auto-hides, so maximised windows cover the screen too. Ignore
desktop (Progman/WorkerW), shell (Shell_TrayWnd), cloaked windows and our own
process. `system_idle_seconds()`, `play_sound(path)` (winsound async).

### engine/manager.py
`PetManager(QObject)`: owns `PetLibrary`, `AppSettings`, running `PetWindow`s;
`start_running()`, `spawn(rec, drop_in=True)` (bottom-right of the primary
screen, shifted left to avoid overlapping other pets), `show_pet/hide_pet`,
`delete_pet`, `apply_settings`, fullscreen watcher (1.5 s poll; hide+pause
pets on that monitor when `fullscreen_friendly`), debounced position saving.
Signals: `petsChanged`.

## ui (PySide6 widgets; consumer-app polish)

Design language (keep consistent):
- Warm cream window `#FFF9F2`, surfaces `#FFFFFF`, ink `#2D2A32`, muted
  `#7A7380`, primary violet `#7C5CFF` (hover `#6A4BEB`, tint `#F1ECFF`),
  coral accent `#FF8A65`, success `#2EB67D`, border `#ECE4DA`,
  checkerboard `#FFFFFF`/`#EFE9E2`.
- Font: Segoe UI Variable (fallback Segoe UI). Title 26 px semibold, body 15 px,
  buttons 16 px semibold. Generous spacing (24/16/8 grid). Radius 14-24.
- Primary buttons: pill, 48 px high. Secondary: outlined pill. Big picture cards.
- Icons/illustrations drawn with QPainter paths (crisp at any DPI); no emoji.
- Copy: short, warm, zero jargon. Never say "error", "file path", "PNG alpha".

Modules: `theme.py` (palette, fonts, QSS, icon painters), `widgets.py`
(PrimaryButton, SecondaryButton, DropZone, CheckerboardView, PetPreview (live
idle preview using engine.renderer + controller), Segmented, Toggle, Banner),
`wizard.py` (WizardWindow + flow), pages `welcome.py`, `processing.py`,
`preview.py`, `editor.py` (Keep/Erase brushes, Undo, brush size, Done/Cancel),
`personality.py` (name + 4 cards), `tray.py`, `library_window.py` (My Pets),
`settings.py` (Settings + Advanced + About + Copy support info).

## main.py and selftest.py (written)
`main.py [picture] [--background] [--new] [--selftest REPORT] [--debug]`.
Null stdout/stderr in the windowed exe, logging + crash handlers, HiDPI
PassThrough, quitOnLastWindowClosed False, per-user single instance via
QLocalServer (a second launch sends `{"action": "show"}` /
`{"action": "open", "path": ...}` / `{"action": "noop"}` to the running one),
the named mutex `PetMaker.Running.Mutex` (the uninstaller checks it), the
AppUserModelID, theme, model warm-up, then hands over to `ui.app.PetMakerApp`.
Any startup failure is logged and shown as one kind message box.
`selftest.py` runs the real pipeline headless in a temp data folder and writes
a JSON report (build.bat runs it against both built executables).

## ui/app.py (the app's conductor)
```python
class PetMakerApp(QObject):
    def __init__(self, qapp: QApplication)       # loads settings, creates PetManager + tray
    def start(self, *, background: bool, picture: Path | None = None, new: bool = False) -> None
        # restore running pets; tray icon; then (unless background):
        #   picture -> wizard with that picture; no pets or new -> wizard; else -> My Pets window
    def handle_message(self, msg: dict) -> None  # from a second launch: show / open / noop
    def open_wizard(self, picture: Path | None = None) -> None
    def open_library(self) -> None               # "My Pets"
    def open_settings(self) -> None
    def quit(self) -> None                       # save positions, close everything, qapp.quit()
```
Only one wizard / library / settings window at a time (re-raise if open).

## Deviations
- engine (stage 2, all additive; the contract names above still work):
  - `Effect.at` (offset from the feet, None = above the head) and kind `"note"`.
  - `Personality` also has `walk_distance`, `follow_chance`, `sway_degrees`.
  - `motion.Pendulum.angle` is QPainter's clockwise rotation of the hanging body about the pivot (positive swings the lower body left); `bump(t)` added.
  - `PetSprite` also has `image` (the scaled PIL image) and `bounds(pose) -> (l, t, r, b)` relative to the feet.
  - `PetWindow` also has `dispose()` (close for good), `paused`, `sprite`, `overlay`. Its resting window is tight around the pet and grows for jumps/swings (Windows copies the whole layered window every frame; two resting pets measured 0.8 % of one CPU thread).
  - `EffectsOverlay(always_on_top, rng)`: `emit_effect(kind, origin, count, size)`, `say(text, head_top)`, `follow(head_top)`, `step(dt) -> bool`, `clear()`, `active`, `needs_smooth`.
  - A saved position on no screen (monitor unplugged) puts the pet on the nearest screen's floor at once.
- imaging/cutout.py: widening the flood tolerance for JPEG noise is undone when it claims pixels far from the previous fill (it was eating pastel characters close to the background colour).
- imaging/pixelate.py: `pixelate(img, grid_height, colors=24, *, outline=True)`; the default 1-px outline grows the art to (grid_height + 2) tall and (width + 2) wide (one extra colour); `outline=False` gives exactly grid_height. The art's bottom row can be empty, so take the feet from `find_anchor(art)`, not from the image edge.
- **Pixel-art look draws frames, not poses** (added after the owner tried 1.0.0:
  "just a cut-out with weird physics"). `engine/frames.py` builds
  Quiet-Knight-style sprite frames from the pixelated picture; `Pose` gained
  `state` and `t` so the renderer can pick the frame. The controller is
  unchanged and still owns position, timing and every decision. The pixel-art
  look is now the default in the wizard.
- **Pixel detail instead of a fixed grid** (after the owner found 32 rows too
  coarse): pets store `pixel_detail` (fine/normal/chunky = 2/3/4 screen px per
  art pixel) and `pixel_grid` became a property derived from size and detail.
  1.0.0 files that carry a `pixel_grid` number load with fine detail.
