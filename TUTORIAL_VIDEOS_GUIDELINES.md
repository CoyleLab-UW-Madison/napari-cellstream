# TUTORIAL_VIDEOS_GUIDELINES.md

Design and engineering standards for recording `napari-cellstream` and `cellstream` GUI tutorial videos.

## 1. Core Pacing: Call-and-Response Choreography

Never print explanatory text while the cursor is moving, and never move the cursor while text is typing. Respect single-focus human attention using two strict choreography modes:

1. **Mode A — Call Then Act (`call_then_act`)** *(Instructional prompts)*
   - Display a new dialogue prompt and type 100% of it out while the GUI and mouse cursor remain **completely still** (`~64 chars/s`, with natural `3`-frame punctuation beats on `,` `:` `—` `.`).
   - Hold a calm reading pause after typing completes (`digest_s = max(1.15, min(1.75, 0.55 + 0.055 * n_words))`) while the animated `...` pulses at the end of the line.
   - **Only then** glide the cursor, interact with the widget, and pause `0.40–0.65 s` before the next call.
2. **Mode B — Point Then Explain (`point_then_explain`)** *(Inspecting plots or newly revealed results)*
   - First glide the cursor to the region of interest or reveal the new layer/plot, apply the highlight box, and settle (`~0.25 s`) so the viewer's eye locks on target.
   - **Then** type 100% of the commentary while the cursor holds still, lingering `1.8–2.6 s` so the viewer can read and inspect the data together.
3. **Runtime Safety Invariant**: Enforce `int(round(typed_chars)) >= total_chars` inside `move_cursor()` so simultaneous text printing and pointer motion cannot regress accidentally.

## 2. Screen Layout, Typography & Rich Typewriter Box

- **Frame geometry**: `1920×1080` at `30 fps` (`1920×968` live dark-themed Qt GUI + `112 px` bottom dialogue panel). Never cover the microscopy canvas or sidebars with floating overlays.
- **Direct entry**: Start frame `0` directly inside the live workspace — no intro or outro splash cards, and no `"No Audio • Text Guide"` badges.
- **Arial / Helvetica aesthetic**: Use installed system `Arial` (`Arial.ttf`, `Arial_Bold.ttf`, fallback `NimbusSans`) across PIL dialogue/HUD overlays, `matplotlib.rcParams["font.sans-serif"]`, and the Qt stylesheet (`QWidget { font-family: "Arial", "Nimbus Sans", sans-serif; }`).
- **Inline rich emphasis**: Draw viewers' eyes to what matters using fixed pre-wrapped tokens (measured with `draw.textlength` so words never reflow mid-line):
  - `**white bold**` — general emphasis & key mechanics
  - `{cyan:...}` — UI buttons, menus, shortcuts (`Load Image`, `Shift + Click`, `False-Color Spectra`)
  - `{gold:...}` — numeric settings, frequency/scale bands, fps, contrast/opacity bounds (`15 fps`, `18–85 mHz`, `90–145`)
  - `{green:...}` — biological interpretation & segmentation-free insights (`Channel 1 (MinD)`)
  - `{coral:...}` — layer/channel names (`FFT_z_score`, `amp`, `freq`)
- **Animated cursor/ellipsis**: Render a subtle blinking caret while typing and a cycling `.` → `..` → `...` (`9` frames per dot) positioned tightly after the last visible character (`last_xy` measured with `.rstrip(" ")`). Cache the static GUI bitmap during `hold()` so the typewriter and `...` animate smoothly at `30 fps`.

## 3. Authentic Mouse & Widget Mechanics

- **Real cursors & paths**: Use a 2× supersampled anti-aliased arrow cursor (and I-beam cursor when typing inside `QLineEdit` spinboxes), moving along gentle cubic Bézier arcs with minimum-jerk easing ($10u^3 - 15u^4 + 6u^5$). Never draw fake bullseye click ripples; show subtle cursor depression (`dx=+1, dy=+1`) and real button `.setDown(True)` presses.
- **Scroll-clipped highlights**: Before starting `call_then_act(..., highlight=widget)`, ensure `widget` is scrolled into view inside any ancestor `QScrollArea`, and clip drawn highlight rectangles strictly to enclosing `QScrollArea.viewport()` bounds so scrolled-off controls never bleed over adjacent panels.
- **No invisible property mutations**:
  - Toggle visibility and active selection by clicking exact `QtLayerList` eye icons and rows (`x + 43` and `x + 150` on `len(vm.layers) - 1 - index`).
  - Open and composite real top-level Qt popups (`QComboBox.showPopup()`, `QtPlayButton.popup`) over the captured main window using global coordinates.
  - Highlight (`selectAll()`) and type spinbox numbers character-by-character before committing the value.
  - Lock the cursor directly to moving slider handles for `contrast limits`, `opacity`, and `QtDims` scrubs.

## 4. Microscopy & Scientific Clarity

- **Spike-free single-pixel exemplars**: Screen candidate interior pixels programmatically before recording (low crest factor and frame-to-frame jump, high spectral SNR in both channels) so Pixel Inspector traces look clean and representative.
- **Grayscale intensity & perceptible speed**: Display raw intensity movies and amplitude/power layers (`amp`, `FFT_z_score`) in `gray` with tuned contrast limits; configure playback at `12–15 fps` so `~15–20` frame biological cycles take `~1.0–1.5 s` on screen.
- **Scale & motivation**: Scroll-zoom (`2.5–3.8×`, `NEAREST` at high zoom or `BILINEAR` up to `2.1×`) onto clean cells so spatial wavefronts are clear. Motivate downstream bounds (`max_bin`, `min_slice..max_slice`, `min_scale..max_scale`) directly from the observed Pixel Inspector spectrum and scalogram.
- **Overlay conventions**: Blend multi-layer CWT visualizations using real napari layer ordering (`freq` above `amp`) and animate lowering `freq` opacity (`~0.42`) over grayscale `amp` to showcase live FM-barcoded dynamics.

## 5. Audio Bed & Headless Technical Stack

- **Background soundtrack**: Generate an original, royalty-free chill lo-fi hip-hop instrumental (`76 BPM`, swung Rhodes jazz chords, sub bass, dusty boom-bap drums, master low-passed at `3.4 kHz`, cosine fade-in/out) scaled to **5% amplitude** (`max_volume ≈ -27 dB`, `mean_volume ≈ -42 dB`) and muxed via `ffmpeg` (`-c:v copy -c:a aac -b:a 192k`).
- **Headless Qt rendering**: Run with `QT_QPA_PLATFORM=offscreen` + `ViewerModel` + `NapariCanvasProxy` (implementing real napari `BLENDING_MODES`). Attach `@thread_worker` completion signals synchronously inside the button trigger (`trigger_worker_button`) to prevent completion races, and manage CUDA memory cleanly (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `gc.collect(); torch.cuda.empty_cache()`, `blocks = "128"` for full-res CWT).
- **Reference implementation**: [`TUTORIALS/tutorial_01_fft_and_cwt_barcodes/record_tutorial_01_video.py`](https://github.com/CoyleLab-UW-Madison/cellstream/blob/cellstream2/TUTORIALS/tutorial_01_fft_and_cwt_barcodes/record_tutorial_01_video.py) in `cellstream`.
