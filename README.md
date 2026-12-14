# PetMaker

Turn one picture into a little pet that lives on your desktop.

Drop in a picture of a character, an animal or a toy. PetMaker cuts it out and
brings it to life: it breathes, looks at your mouse, wanders along the bottom
of your screen, hops when you click it, and naps when you leave it alone.

![](assets/icons/petmaker.png)

---

## Getting PetMaker

There are two ways. Both work on Windows 10 and Windows 11 (64-bit), and
neither needs anything else installed.

**The installer** – `PetMaker-Setup-1.0.0.exe`
Double-click it, then click **Install**. It installs just for you, so it
doesn't ask for an administrator password. PetMaker then appears in your Start
menu.

**The portable app** – `PetMaker-Portable.exe`
Nothing to install: put it anywhere (your Desktop, a USB stick) and
double-click it. It takes a few seconds longer to open than the installed one.

### "Windows protected your PC"

The first time you open it, Windows may show a blue box that says **Windows
protected your PC**. That happens because PetMaker is a new program that isn't
signed with a paid certificate yet. It doesn't mean anything is wrong.

1. Click **More info**.
2. Click **Run anyway**.

Windows remembers your choice, so you'll only see this once.

---

## Making a pet (three steps)

1. **Drop a picture** onto the big box, or click the box to choose one.
   You can also copy a picture and press **Ctrl + V**.
   PNG, JPG, WEBP and GIF all work. For a moving GIF, the first frame is used.
2. **Check the cut-out.** Your pet appears, already breathing, as a crisp
   little pixel-art sprite, like a character from a retro game. Pick a size
   (Tiny, Small, Medium or Large) and the **Pixel detail**: *Fine* keeps the
   most of your picture, *Chunky* looks the most retro. Bigger pets get more
   pixels, so they keep more detail. Prefer your picture exactly as it is?
   Switch off **Pixel-art look**. Then click **Looks good**.
3. **Name it and pick a personality**, then click **Create my pet**.

Your pet drops onto the bottom of your screen. That's it!

### The four personalities

| | |
|---|---|
| **Calm** | Mostly still. Breathes slowly and naps now and then. |
| **Playful** | Bouncy. Wanders around, hops and shows off. |
| **Sleepy** | Dozes off easily. Slow, soft and cosy. |
| **Curious** | Watches your mouse and comes over to see what you're doing. |

### If the cut-out isn't quite right

Click **Fix the cut-out**. You get a brush:

- **Keep** paints parts of your character back in.
- **Erase** removes bits that shouldn't be there.
- Make the brush bigger or smaller with the slider, and use **Undo** whenever
  you like.

The parts that were removed stay faintly visible, so you can see what to bring
back. When a picture is very busy, PetMaker opens the brush for you and says
so.

### Pictures that work best

- One clear character, fully in the picture (feet included!).
- A plain background or a sticker-style picture is easiest. Photos work too,
  but busy photos may need a quick touch-up.
- Pictures that already have a see-through background are used exactly as
  they are.
- Very small pictures, like pixel-art sprites, are enlarged so they stay crisp.
  The Pixel-art look suits them best.

---

## Living with your pets

- **Click** your pet and it jumps with a little heart.
- **Double-click** it for a spin.
- **Drag** it anywhere: it swings as you carry it. Let go and it falls back
  down, and you can even throw it.
- **Right-click** it for its own menu: put it to sleep, change it, hide it.
- **Hover** over a sleeping pet, or click it, to wake it up.
- Pets are see-through around their edges: clicks there go straight to
  whatever is behind them.
- Each pet remembers where you left it, even after a restart.
- When a game or video fills the screen, pets step aside, then come back
  afterwards.

### The little icon by the clock

PetMaker lives in the corner of your taskbar, next to the clock (you may need
to click the small **^** arrow to see it). Click it to open **My Pets**, or
right-click it for:

- **My Pets** – all your pets. Switch each one on or off the desktop, change
  it, save it as a file, or delete it.
- **Make a new pet**
- **Hide pets / Show pets** – tuck them all away for a moment.
- **Settings**
- **Quit PetMaker**

You can have as many pets as you like, and several on the desktop at once.

### Sharing a pet

In **My Pets**, click **⋯** on a pet and choose **Save as a file…**. You get one
`.pet` file. Send it to a friend, and they open it with **Open a pet file** in
their My Pets. Only the cut-out pet is inside the file, never your original
picture.

---

## Settings

| Setting | What it does |
|---|---|
| **Quiet mode** | Pets just breathe and look around. No walking or hopping. |
| **Always on top** | Pets stay in front of your windows. |
| **Step aside for fullscreen** | Pets hide while a game or video fills the screen (on by default). |
| **Start with Windows** | PetMaker opens quietly when you sign in, with your pets. |
| **Size / Behaviour** | Change all your pets at once. |
| **Speech bubbles** | Now and then a pet says something kind. You can write your own lines. Off by default. |
| **Soft sounds** | A tiny pop when you click a pet. Off by default. |

---

## Your privacy

PetMaker works **completely offline**. There are no accounts, nothing is
tracked, and it never connects to the internet. Your pictures never leave your
computer. (The same words are in **Settings → About**.)

Your pets and settings are kept in your own user folder
(`%APPDATA%\PetMaker`).

---

## What to know (honest limits)

- **Your pet is made from one picture.** In the pixel-art look its moves are
  little frames built from that picture: its head bobs as it breathes, it
  waddles, hops, twirls, sits, blinks and closes its eyes to sleep. Legs and
  arms don't move separately, though, and it can't draw new poses or the back
  of your character. With the pixel-art look switched off, the picture itself
  gently squashes, tilts and hops instead.
- **Busy photos may need a touch-up.** Cutting out works best with one clear
  character. With a crowded photo, use the Keep/Erase brush for a few seconds.
- **The "Windows protected your PC" message** (see above) appears because the
  app isn't code-signed. Signing costs money every year: roughly $10 a month
  for Microsoft's own signing service (only available to individuals in the US
  and Canada), or about $130–$600 a year for a certificate from a company like
  SSL.com or DigiCert. Even signed apps can show the message until enough
  people have downloaded them.
- **Pets live on the bottom edge of a screen.** They walk along the taskbar
  area of the screen they're on, not on top of windows.
- **Windows only.** There's no Mac or Linux version.

---

## Removing PetMaker

- **Installed:** open **Settings → Apps → Installed apps** in Windows, find
  **PetMaker**, and click **Uninstall**. It asks whether to keep your pets for
  next time.
- **Portable:** quit it from the little icon by the clock and delete the file.
  To remove your pets too, delete the folder `%APPDATA%\PetMaker`.

---

## If something goes wrong

- If PetMaker won't open, restart your computer and try again.
- If a pet looks wrong, open **My Pets**, click the pencil on that pet, and try
  **Touch up the picture**, a different size, or **Turn around** if it walks
  backwards.
- To ask someone for help, open **Settings** and click **Copy support info**,
  then paste it into your email. It contains details about your computer and
  PetMaker, but not your pictures, and your user name is hidden.
