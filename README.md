# comet_phot — comet total magnitude (m1) from one Seestar image

English | [日本語](README.ja.md)

`comet_phot.py` is a single, self-contained script. It needs numpy and requests, plus matplotlib for the aperture picture. It measures the total magnitude of a comet on **one stacked, plate-solved image**: the Seestar's own `Stacked_*.fit`, or the G file from Siril's *Split Channels*.

## From Siril (the usual way)

1. Open the stacked image in Siril. Use the RGB image as it is: the script takes its green plane itself.
2. Plate solve it if it has no WCS yet (**Tools → Astrometry → Image Plate Solver**). Without a WCS there is no catalogue zero point, only an instrumental magnitude.
3. Optionally, draw a selection box around the comet. The selection then gives the comet's position, and no designation is needed.
4. Run `comet_phot.py` from the Scripts menu. A small window asks for:
   - **Comet designation** — used to find the comet with JPL Horizons when there is no selection, and as the name in the report.
   - **Rough comet magnitude** — comparison stars are taken within ±3 mag of it.
   - **Aperture radii in arcsec** — optional; leave blank for the default.
   - **Sky annulus in arcmin** (inner, outer) — optional; leave blank to place it automatically.
5. The result appears in Siril's log and in a message box. The chosen aperture (red), the sky annulus (cyan) and the comparison stars that were used (green) are drawn on the image. The files go to `comet_<image>/` in Siril's working directory.

Arguments can also be passed with Siril's `pyscript` command, for example `pyscript comet_phot.py --no-dialog` with a selection drawn.

## From a terminal

```bash
python comet_phot.py Stacked_comet.fit --name "C/2025 A6" --mag-guess 9
```

## Options

- **`--name`** — the comet's designation. Its position comes from JPL Horizons at the middle of the exposure: DATE-OBS − TOTALEXP/2 for a Seestar stack (its DATE-OBS is the end of the run), otherwise DATE-OBS + EXPTIME/2. The position is topocentric when the header has SITELAT/SITELONG.
- **`--radec RA DEC`** (degrees) or **`--xy X Y`** (the pixel as Siril's status bar shows it, y counted from the top) — use these instead of `--name`.
- **`--radii`** (px) or **`--radii-arcsec`** — the aperture radii of the growth curve. The default is 20″ to 300″.
- **`--sky-arcmin INNER OUTER`** — the sky annulus in arcmin. By default it is placed automatically. Only the radii inside it are used.
- **`--mag-guess`** — a rough comet magnitude. Comparison stars are taken within ±3 mag of it.
- **`--saturation`** — the pixel value taken as clipped. By default it is found from the image.
- **`--out`** — the output folder. The default is `comet_<image>/` next to the image (from Siril: in its working directory).
- **`--no-dialog`** — from Siril: skip the settings window.

## What it does

1. **Green channel** — the script reads plane 2 of an RGB stack, (G1+G2)/2 of a Bayer image (binned 2×2, with its WCS), or a mono image as it is. The result is reported as **G (≈V)**, with no colour correction.
2. **Centring** — the comet is first centred on its brightest point, then on the centre of its light: the centroid of the region brighter than half its peak, with stars filtered out. A comet that moved during the run is a trail on a stack aligned on the stars, and this puts the apertures on the middle of the trail, so a selection or a position at either end of it gives the same result.
3. **Growth curve** — the script measures the comet's flux in circular apertures of increasing radius. The sky annulus goes where the coma fades into the sky: the first radius where the radial profile (clipped mean of rings) stops falling. Beyond it a Seestar stack's sky can brighten again, so a far annulus would over-subtract. The sky level is a clipped mean, not a median, because a median of a Seestar stack's integer pixels is rounded to a whole ADU. With `--sky-arcmin`, or with radii you set yourself, the annulus is the one you give, or one just outside the largest aperture. Field stars inside the coma are measured on their own (with a wing correction from stars away from the comet) and taken out; a star on the edge of an aperture only by the share of its light inside it. A clipped star cannot be taken out, so the radii that reach one are not used for m1.
4. **Zero point** — the comparison stars are APASS DR9 stars from the first VizieR mirror that answers, or AAVSO VSP stars when no mirror answers. Clipped, crowded and outlying stars are left out.
5. **m1** — the plateau is the first three radii in a row that agree within 0.03 mag, and m1 is read at the middle one. The curve often goes astray again at larger radii (more field stars, a clipped star, the sky gradient), so the radii beyond the plateau are not used. The error adds the spread around the chosen radius to the noise and the zero-point scatter.

## When the growth curve does not level off

A large, faint coma (29P, for example) is measured against a sky that must be right to a fraction of an ADU: over a 4′ aperture, 0.5 ADU is as much light as the comet. When the result says **NOT LEVELLED** and the curve turns fainter at larger radii, the sky in the annulus is brighter than under the coma:

- Check where the coma ends. Siril's log shows each "Coma edge candidate" tried and the "Sky annulus" used. Set the sky annulus just beyond where the coma ends (window field, or `--sky-arcmin INNER OUTER`), not far out: the background of a Seestar stack is often a shallow bowl.
- **Measure the original stack first.** Background Extraction is rarely needed, because the annulus sits next to the coma. If you use it, choose **Polynomial** (degree 1–2) and keep the samples away from the coma. **Never use RBF:** it follows the faint outer coma and takes it away as background. On 29P it made the comet 0.1–0.8 mag too faint, sometimes with a growth curve that looked levelled.
- Report the value as approximate. The error it gives includes the spread around the chosen radius.

## Output

| File | Contents |
|---|---|
| `comet_result.txt` | The growth curve, m1, the zero point, and notes |
| `comet_growth.csv` | Each radius: flux, magnitude, and the field stars taken out |
| `comet_comps.csv` | Each comparison star: V, flux, zero point, and whether it was used and why not |
| `comet_apertures.png` | Every aperture, the sky annulus and the comparison stars, drawn on the image |

## Tests

```bash
python -m pytest -q tests
```

## Acknowledgements

The Seestar workflow (green-channel photometry, catalogue fallback from VizieR to AAVSO VSP) follows [star_var_script](https://github.com/jperret21/star_var_script) by Jules Perret and its fork [RygelThe16th/star_var_script](https://github.com/RygelThe16th/star_var_script).

## License

GPL-3.0 — see [LICENSE](LICENSE). Siril and its Python module sirilpy are GPL-3.0 as well.
