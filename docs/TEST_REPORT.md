# PetMaker 1.0.0 – test report

Tested on 14 Dec 2026, on the development PC: Windows 11 Pro (build 26300),
Ryzen 5 7535HS, one 1920×1200 screen at 100 % scale, taskbar set to auto-hide.
Everything below was run for real. Anything that *wasn't* tested is listed at
the end, not hidden.

## 1. Automated tests – 230 passed

`.venv\Scripts\python.exe -m unittest discover -s tests` → **239 tests OK in about 54 s**.
They run offscreen, in a throwaway data folder, with a fake registry.

| Suite | Tests | Covers |
|---|---|---|
| test_loader | 62 | every format; EXIF rotation; CMYK and 16-bit; animated GIF/WebP; corrupt, empty, truncated and fake files; a 40000×40000 "bomb" header; huge files |
| test_cutout | 26 | the transparency, plain-background and AI routes; white faces inside outlines; JPEG noise; a pastel character close to the background colour (regression); self-grading |
| test_regions, test_anchor_pixelate | 37 | connected components; feet detection; pixel-art conversion |
| test_engine_brain | 34 | landing, breathing, quiet mode, facing the cursor, walks, cooldowns, curious following, sleep/wake, click jump, spin, drag pendulum, throw, a 10-minute soak, all personalities |
| test_frames | 7 | the pixel-art frames: every state has one, one canvas, only the picture's colours, feet on the floor, head never distorted, blinking and sleeping eyes, timing and looping |
| test_engine_body | 25 | sprite, window, overlay, frame-rate switching, DPI, a remembered position on a missing monitor |
| test_manager | 8 | restoring pets, a broken pet skipped, spacing new pets, saved positions, hide/show/delete, settings reaching every pet, fullscreen pausing on the right monitor only |
| test_storage | 18 | settings round-trip and broken files; library; `.pet` export/import including hostile zips (path tricks, fake PNGs, too many entries); Start-with-Windows against a fake registry; support info hiding the user name |
| test_ui | 22 | the wizard end to end (3 clicks), defaults, unclear picture → brush, broken files → kind message (no "error"/"traceback" words), paste, tiny sprite → pixel art; editor Keep/Erase/Undo; My Pets toggle/edit/delete; settings applied at once; tray hide/show; quit saving positions; second-launch messages |

## 2. Test pictures (all drawn by code, no copyrighted characters)

`samples/` has 9 pictures plus 9 deliberately broken or tricky files; see
`samples/README.md`. Cut-out results from `tools/preview_cutouts.py` (contact
sheet in `samples/out/`):

| Picture | Route | Kept | Result |
|---|---|---|---|
| 01 transparent PNG | transparency | 46.1 % | ✅ clean, soft edges kept |
| 02 cartoon on a solid colour | plain background | 40.4 % | ✅ white belly inside the outline survives |
| 03 object on a plain table (photo-like) | AI | 8.1 % | ✅ mug and handle kept; table, wall and shadow gone |
| 04 busy photo | AI | 11.3 % | ✅ bear kept; bookcase gone |
| 05 very large (6400×4800, 31 MP) | AI | 14.7 % | ✅ load 0.2–0.3 s + cut-out 1.2–1.6 s, scaled down with a note |
| 06 tiny sprite (24×28) | transparency | 54.3 % | ✅ enlarged crisply + note; pixel-art look switched on |
| 07 sticker on white (rough JPEG) | plain background | 38.3 % | ✅ white wool kept, no speckles |
| 08 animated GIF / 09 lossy WebP | transparency | 35–43 % | ✅ first frame / alpha kept |
| tricky: no subject | AI | – | ✅ "couldn't find the character clearly" → brush opens |
| tricky: corrupt, empty, not a picture, truncated, huge header | – | – | ✅ refused with a kind message, never a traceback |
| tricky: CMYK, 16-bit grey, EXIF-rotated | plain | – | ✅ correct colours / range / orientation |

Every successful cut-out has 0 stray "dust" pixels (invisible pixels that would
still catch clicks).

## 3. Live checks on the real desktop

| Check | How | Result |
|---|---|---|
| **Click-through** | `tools/live_pet.py`: Windows' own `WindowFromPoint` on an opaque and a transparent pixel of 2 pets | ✅ opaque → the pet; transparent → the window behind (both pets) |
| **Two pets at once** | same run, two pets with different personalities | ✅ landed side by side, independent |
| **Idle CPU** | `process_time` vs wall clock, 8 s with 2 resting pets | ✅ **0.8 %** of one CPU thread (5 FPS, tight windows); 6 % while one plays at 30 FPS |
| **Click jump, speech bubble, sleep (dim + Zzz), spin, drag swing, throw + land** | screenshots in the same run | ✅ all as designed |
| **Whole app flow** | `tools/live_app.py`: wizard → preview → name → create → My Pets → Settings | ✅ picture → live preview in **0.9 s**; pet on the desktop **2.5 s** after the picture went in |
| **Fullscreen step-aside** | another process opened a borderless fullscreen window for 4 s | ✅ pet hidden 2.0–5.0 s, back at 5.3 s (this test found a real bug, fixed: Qt's screen names are monitor models, so pets are now matched to the monitor through Windows) |
| **Second launch** | `main.py --background`, then `main.py picture.png` | ✅ handed to the running copy in 1.1 s; wizard opened with the picture |
| **Pixel-art look, built app** | the owner's own pet reopened from the rebuilt `dist\PetMaker\PetMaker.exe --background`, screen captured | ✅ crisp sprite frames on the desktop (no smoothing, no tilt); 1.3 % of one CPU thread over 12 s |
| **Positions persist** | unit test across two app instances | ✅ same spot after restart |

## 4. Built app

`build.bat` finished with exit code 0. It ran the tests, PyInstaller 6.22.3 and Inno Setup 6.7.3.

| File | Size |
|---|---|
| `dist\PetMaker-Setup-1.0.0.exe` (installer) | 49 MB |
| `dist\PetMaker-Portable.exe` (single file) | 69 MB |
| `dist\PetMaker\` (the app folder the installer ships) | 162 MB unpacked |

| Check | Result |
|---|---|
| Built-in self-test (Qt, assets, AI model, cutting out a photo and a cartoon, drawing, saving a pet), run by build.bat | ✅ both exes |
| Self-test again with **no Python on PATH** (PATH = Windows only, no venv, no PYTHONHOME) | ✅ folder app 1.5 s, portable 4.7 s |
| Real window, no Python on PATH: opened with a picture → cut out → live preview | ✅ folder app **1.6 s** from a cold start, portable **4.5 s** (it unpacks itself first); real fonts, icon and preview look right |
| Warnings or errors in the app's log during those runs | ✅ none |

**Installer, installed and removed for real on this PC (with the owner's OK):**

| Check | Result |
|---|---|
| Silent install (`/VERYSILENT`) | ✅ exit 0 in 18.6 s, into `%LOCALAPPDATA%\Programs\PetMaker` (144 files, 166 MB) |
| No admin rights, nothing machine-wide | ✅ no UAC prompt; uninstall entry only under HKCU, nothing under HKLM |
| Start menu entry; no desktop icon unless asked | ✅ `PetMaker.lnk` in the user's Start menu; no desktop shortcut |
| "Installed apps" entry | ✅ "PetMaker 1.0.0" |
| The installed app, no Python on PATH | ✅ self-test passed in 5.1 s (Qt, assets, AI model, both cut-outs, drawing, saving a pet) |
| Uninstall while another PetMaker (a portable/dev copy) runs | ✅ it closed only copies inside the install folder and left the other one running. The first version used `taskkill /IM PetMaker.exe`, which would have closed every PetMaker on the PC; this test caught it and it was fixed |
| Uninstall removes everything it added | ✅ folder, Start menu entry and installed-apps entry gone (7 s); the pets folder in `%APPDATA%` kept (silent uninstall keeps it; an interactive one asks) |

## 5. Not tested (honestly)

- **Multiple monitors and changing DPI/scale live**: this PC has one screen.
  The logic exists (each pet uses the screen it stands on, rebuilds its picture
  when the scale changes, and snaps to the nearest screen if its monitor
  disappears) and is unit-tested offscreen, but not with real hardware.
- **Dragging a file in from Explorer** with a real mouse: the drop handler is
  tested with synthetic drops and the same code path as "click to choose", but
  no human mouse was used (I never move your mouse).
- **Windows 10**: built for and set to require Windows 10+, but only run on Windows 11.
- **A fresh PC with nothing installed**: the exe was run with Python removed
  from PATH and no venv, which is a good stand-in but not a clean machine or VM.
