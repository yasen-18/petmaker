# Sample pictures

Every picture here is original artwork drawn by code: no real characters, brands,
logos or text. To rebuild them all (same files every time, about 40 s):

    .venv\Scripts\python.exe tools\make_samples.py          # everything
    .venv\Scripts\python.exe tools\make_samples.py 03 tricky # just some

| File | What it tests | What should happen |
|---|---|---|
| `01_transparent_pet.png` | 600x700 pink mochi with a sprout, already on a see-through background, soft edges | Used as it is ("transparency" route); soft edges kept; feet found at the bottom centre |
| `02_cartoon_on_color.png` | 800x900 outlined bird on flat teal, with a big **white** face and belly inside the outline | Plain-background flood fill removes only the teal connected to the edges; the white belly stays |
| `03_object_on_table.jpg` | 1600x1200 photo-like glazed mug on a wooden table: wall, light falloff, contact shadow, noise, JPEG q88 | AI cut-out keeps the mug and its handle (the hole in the handle may go); wall, table and shadow go |
| `04_busy_photo.jpg` | 1600x1200 plush bear in focus in front of a cluttered, blurry bookcase with bokeh lights | AI cut-out keeps the bear; the busy background goes |
| `05_very_large.jpg` | 6400x4800 (31 MP, ~2.4 MB) plush bunny on a studio backdrop | Loads without stalling, scaled down to the 2048 px working size with a friendly note; cut-out works |
| `06_tiny_sprite.png` | 24x28 pixel-art chick on transparency | Enlarged with nearest-neighbour (stays crisp) plus a friendly note; suits the pixel-art look |
| `07_sticker_white.jpg` | 900x800 outlined sheep on **white**, rough JPEG (q70); white wool touches the white edge colour | Plain-background route; the white wool inside the outline survives; no JPEG speckles left around it |
| `08_animated.gif` | 4-frame bouncing mochi, transparent background | First frame used (a complete character), transparency kept |
| `09_lossy.webp` | Lossy WebP bee with alpha, including half see-through wings | Loads with its transparency (route "transparency") |
| `tricky/no_subject.jpg` | Busy pebble texture filling the frame, no main subject | Kind message that we couldn't find the character (problem "too-much" or "scattered"); never a crash |
| `tricky/corrupt.png` | Random bytes with a .png name | Kind "we couldn't open this picture" message |
| `tricky/empty.png` | 0 bytes | Kind "this file is empty" message |
| `tricky/not_a_picture.png` | A plain-text shopping list with a .png name | Kind "this isn't a picture" message |
| `tricky/truncated.jpg` | A real JPEG cut in half | Kind "this picture seems damaged" message; never a crash or a traceback |
| `tricky/huge_header.png` | 69-byte, well-formed PNG whose header claims 40000x40000 | Refused before decoding (far too many pixels), with a kind message; no memory spike |
| `tricky/cmyk.jpg` | Print-colour (CMYK) JPEG of the bee on white | Converted to screen colours; looks like the bee, not inverted or neon |
| `tricky/rotated_exif.jpg` | Stored lying on its side with EXIF orientation 6 | Turned upright on load: 600 wide x 700 tall, sprout on top |
| `tricky/grey16.png` | 16-bit greyscale gradient with a round critter (values 1500..64000) | Converted to 8-bit using the full range (a grey gradient and a white critter, not all white) |

All samples together are about 4 MB.
