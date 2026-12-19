"""Comet total magnitude (m1) from one Seestar image.

From Siril: load the stacked image (plate solved), draw a selection around
the comet if you like, then Scripts → comet_phot. From a terminal:
python comet_phot.py IMAGE --name "C/2025 A6".

A single self-contained script: numpy and requests, plus matplotlib for the
picture. It measures the comet on one stacked, plate-solved image:

1. the image is read as its green channel: plane 2 of an RGB stack, the mean
   of the two green sites of a Bayer (CFA) image, or a mono image as it is
   (e.g. the G file of Siril's Split Channels);
2. the comet is placed from JPL Horizons (designation + DATE-OBS + the WCS),
   from RA/Dec, or from a pixel, and then centred on its brightest point;
3. a growth curve is measured: the comet's flux in circular apertures of
   increasing radius, with one sky annulus outside the largest. Field stars
   inside the apertures are measured on their own and taken out;
4. comparison stars with a catalogue V (APASS DR9 from VizieR, or AAVSO VSP
   when no VizieR mirror answers) give the zero point. Clipped and
   crowded stars are not used, and outliers are rejected;
5. m1 is read where the growth curve levels off: the smallest radius after
   which a larger aperture adds less than PLATEAU_MAG.

Outputs (in --out): comet_result.txt, comet_growth.csv, comet_comps.csv and,
with matplotlib, comet_apertures.png showing every aperture on the image.

The green channel is close to V but has no colour correction: the result is
a "G (≈V)" magnitude, good to about 0.1–0.3 mag for comet work.

Coordinates are numpy (x, y) = (column, row) as stored in the FITS file, i.e.
FITS pixel − 1, except where a name says "fits".
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np


# ── Tunables ────────────────────────────────────────────────────────────────
#: Default aperture radii (arcsec) of the growth curve.
DEFAULT_RADII_ARCSEC = (20, 30, 45, 60, 90, 120, 150, 180, 240, 300)
#: The growth curve has levelled off where three radii in a row agree within
#: this (or, at its end, the last two). Larger radii often go astray again:
#: more field stars, a clipped star, the sky gradient.
PLATEAU_MAG = 0.03
#: Comet sky annulus: inner radius = this × the largest aperture …
SKY_INNER_FACTOR = 1.3
#: … and width = this × the largest aperture (at least SKY_MIN_WIDTH px).
SKY_WIDTH_FACTOR = 0.5
SKY_MIN_WIDTH = 15.0
#: Comparison stars: aperture and sky annulus in FWHM.
COMP_AP_FWHM = 3.0
COMP_SKY_FWHM = (4.0, 6.0)
#: A neighbour brighter than this share of a comparison star, inside its sky
#: annulus, makes it crowded.
CROWD_SHARE = 0.05
#: Comparison stars wanted from the catalogue, and their V range around the
#: guessed comet magnitude.
N_COMPS = 15
COMP_DVMAG = 3.0
#: Zero-point outliers: rejected beyond this × robust σ.
ZP_CLIP = 2.5
#: Field stars within this many FWHM of the comet's centre are its nucleus /
#: inner coma, not stars to take out.
NUCLEUS_FWHM = 3.0
#: A peak in the coma counts as a field star (and is taken out) only when
#: its flux above the local sky exceeds this × the local noise in its aperture.
FIELD_STAR_SNR = 10.0
#: … and when at least this share of that flux lies within 1 FWHM (a star:
#: ≈0.94; an even excess over the aperture: ≈0.44).
FIELD_STAR_CORE_SHARE = 0.7
#: Without a plateau, a growth curve that turns this much fainter after its
#: brightest point means the sky annulus holds coma light.
TURN_FAINT_MAG = 0.1
#: How many coma-edge candidates are tried, innermost first, while the growth
#: curve still brightens at its largest radius.
MAX_EDGE_TRIES = 6
#: Search radius (px) when centring the comet on its brightest point.
CENTRE_SEARCH = 15
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"

Log = Optional[Callable[[str], None]]


def _log(on_log: Log, msg: str) -> None:
    if on_log:
        on_log(msg)


# ─────────────────────────────────────────────────────────────────────────────
# FITS, WCS, time
# ─────────────────────────────────────────────────────────────────────────────

#: Siril writes 32-bit float images normalised to [0, 1] of the 16-bit range.
FLOAT_SCALE = 65535.0
_DTYPES = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


def _card_value(text: str):
    text = text.strip()
    if text.startswith("'"):
        end = text.find("'", 1)
        while end != -1 and text[end + 1:end + 2] == "'":   # '' is a quote
            end = text.find("'", end + 2)
        return text[1:end if end != -1 else None].replace("''", "'").strip()
    text = text.split("/", 1)[0].strip()
    if text in ("T", "F"):
        return text == "T"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text.replace("D", "E"))
    except ValueError:
        return text


def read_fits_image(path: Path, plane: int = 0) -> tuple[np.ndarray, dict]:
    """Plane *plane* of the primary image as float64, and the header.

    A float image within [-0.5, 1.5] (Siril's normalised format) is scaled
    to the 16-bit range.
    """
    hdr: dict = {}
    with open(path, "rb") as fh:
        while "END" not in hdr:
            block = fh.read(2880)
            if len(block) < 2880:
                raise ValueError(f"{path.name}: not a FITS file, or truncated")
            for i in range(0, 2880, 80):
                card = block[i:i + 80].decode("ascii", "replace")
                key = card[:8].strip()
                if key == "END":
                    hdr["END"] = True
                    break
                if card[8:10] == "= " and key not in hdr:
                    hdr[key] = _card_value(card[10:])
        hdr.pop("END")
        bitpix, naxis = int(hdr.get("BITPIX", 0)), int(hdr.get("NAXIS", 0))
        if bitpix not in _DTYPES or naxis < 2:
            raise ValueError(f"{path.name}: no 2-D image (BITPIX {bitpix}, NAXIS {naxis})")
        nx, ny = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        planes = int(hdr.get("NAXIS3", 1)) if naxis > 2 else 1
        if not 0 <= plane < planes:
            raise ValueError(f"{path.name}: no plane {plane} (NAXIS3 = {planes})")
        dt = np.dtype(_DTYPES[bitpix])
        size = nx * ny * dt.itemsize
        fh.seek(plane * size, 1)
        raw = fh.read(size)
    if len(raw) < size:
        raise ValueError(f"{path.name}: image data truncated")
    img = np.frombuffer(raw, dtype=dt).reshape(ny, nx).astype(np.float64)
    img = img * float(hdr.get("BSCALE", 1)) + float(hdr.get("BZERO", 0))
    if bitpix < 0:
        ok = img[np.isfinite(img)]
        if ok.size and ok.min() >= -0.5 and ok.max() <= 1.5:
            img *= FLOAT_SCALE
    return img, hdr


def _cd(hdr: dict) -> tuple[float, float, float, float]:
    """The CD matrix, from CD_i_j or CDELTi × PCi_j."""
    if "CD1_1" in hdr:
        return tuple(float(hdr.get(k, 0.0)) for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"))
    c1, c2 = float(hdr["CDELT1"]), float(hdr["CDELT2"])
    return (c1 * float(hdr.get("PC1_1", 1)), c1 * float(hdr.get("PC1_2", 0)),
            c2 * float(hdr.get("PC2_1", 0)), c2 * float(hdr.get("PC2_2", 1)))


def sky_to_pixel(ra: float, dec: float, hdr: dict):
    """(RA, Dec) in degrees → 1-based FITS pixel through a TAN projection (SIP
    terms ignored), or (None, None)."""
    try:
        a, b, c, d = _cd(hdr)
        a0, d0 = math.radians(float(hdr["CRVAL1"])), math.radians(float(hdr["CRVAL2"]))
        r1, r2 = float(hdr["CRPIX1"]), float(hdr["CRPIX2"])
    except (KeyError, ValueError, TypeError):
        return None, None
    al, de = math.radians(ra), math.radians(dec)
    cosc = math.sin(d0) * math.sin(de) + math.cos(d0) * math.cos(de) * math.cos(al - a0)
    det = a * d - b * c
    if cosc <= 1e-10 or det == 0:
        return None, None
    xi = math.degrees(math.cos(de) * math.sin(al - a0) / cosc)
    eta = math.degrees((math.cos(d0) * math.sin(de)
                        - math.sin(d0) * math.cos(de) * math.cos(al - a0)) / cosc)
    return r1 + (d * xi - b * eta) / det, r2 + (a * eta - c * xi) / det


def pixel_to_sky(px: float, py: float, hdr: dict):
    """1-based FITS pixel → (RA, Dec) in degrees, or (None, None)."""
    try:
        a, b, c, d = _cd(hdr)
        a0, d0 = math.radians(float(hdr["CRVAL1"])), math.radians(float(hdr["CRVAL2"]))
        r1, r2 = float(hdr["CRPIX1"]), float(hdr["CRPIX2"])
    except (KeyError, ValueError, TypeError):
        return None, None
    xi = math.radians(a * (px - r1) + b * (py - r2))
    eta = math.radians(c * (px - r1) + d * (py - r2))
    den = math.cos(d0) - eta * math.sin(d0)
    al = a0 + math.atan2(xi, den)
    de = math.atan2(math.sin(d0) + eta * math.cos(d0), math.hypot(xi, den))
    return math.degrees(al) % 360.0, math.degrees(de)


def dateobs_to_jd(text: str) -> Optional[float]:
    """JD of an ISO DATE-OBS ("2026-12-18T20:00:00[.sss]"), None if unreadable."""
    try:
        t = _dt.datetime.fromisoformat(text.strip().rstrip("Z"))
    except ValueError:
        return None
    return 2451545.0 + (t - _dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400


def green_mask(pattern: str, xoff: int = 0, yoff: int = 0) -> Optional[np.ndarray]:
    """2×2 boolean mask of the green sites of a Bayer cell ("GRBG" …), as the
    rows are stored; XBAYROFF/YBAYROFF shift it. None for an unknown pattern."""
    p = pattern.strip().upper()
    if len(p) != 4 or set(p) - set("RGB") or p.count("G") != 2:
        return None
    m = np.array([[p[0] == "G", p[1] == "G"], [p[2] == "G", p[3] == "G"]])
    return np.roll(m, (-(yoff % 2), -(xoff % 2)), axis=(0, 1))


# ─────────────────────────────────────────────────────────────────────────────
# Stars
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Star:
    x: float        # numpy column
    y: float        # numpy row
    flux: float     # rough, background-subtracted
    peak: float     # brightest pixel, background included


def _mad_sigma(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) if a.size else 0.0


def _sky_map(img: np.ndarray, box: int = 32) -> np.ndarray:
    """Median of each box × box tile, as an image."""
    ny, nx = img.shape
    ty, tx = max(1, ny // box), max(1, nx // box)
    ry = np.linspace(0, ny, ty + 1).astype(int)
    rx = np.linspace(0, nx, tx + 1).astype(int)
    out = np.empty_like(img)
    for j in range(ty):
        for i in range(tx):
            sl = np.s_[ry[j]:ry[j + 1], rx[i]:rx[i + 1]]
            out[sl] = np.nanmedian(img[sl])
    return out


def _smooth(a: np.ndarray, k: int) -> np.ndarray:
    """k × k box mean (k odd), edges repeated."""
    h = k // 2
    p = np.pad(a, h, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    ny, nx = a.shape
    return (c[k:k + ny, k:k + nx] - c[:ny, k:k + nx] - c[k:k + ny, :nx] + c[:ny, :nx]) / (k * k)


def detect_stars(img: np.ndarray, nsigma: float = 8.0, border: int = 6) -> list[Star]:
    """Local maxima of the 3×3-smoothed, sky-subtracted image above nsigma,
    brightest first; peaks within 3 px of a brighter one are dropped."""
    sub = img - _sky_map(img)
    sig = _mad_sigma(sub)
    if sig <= 0:
        return []
    sm = _smooth(sub, 3)
    ny, nx = sm.shape
    pad = np.pad(sm, 2, constant_values=-np.inf)
    peak = sm > nsigma * sig / 3
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx or dy:
                peak &= sm >= pad[2 + dy:2 + dy + ny, 2 + dx:2 + dx + nx]
    yy, xx = np.mgrid[-6:7, -6:7]
    rr = np.hypot(xx, yy)
    found = []
    for y, x in zip(*np.nonzero(peak)):
        if not (border <= x < nx - border and border <= y < ny - border):
            continue
        cut = sub[y - 6:y + 7, x - 6:x + 7]
        w = np.clip(cut, 0, None) * (rr <= 3)
        if w.sum() <= 0:
            continue
        f = float(cut[rr <= 4].sum() - np.median(cut[rr >= 5]) * (rr <= 4).sum())
        found.append(Star(x + float((w * xx).sum() / w.sum()),
                          y + float((w * yy).sum() / w.sum()), f, float(img[y, x])))
    found.sort(key=lambda s: -s.flux)
    kept: list[Star] = []
    for s in found:
        if all(math.hypot(s.x - k.x, s.y - k.y) > 3 for k in kept):
            kept.append(s)
    return kept


def estimate_fwhm(img: np.ndarray, stars: Sequence[Star], saturation: float) -> float:
    """Median FWHM (px), from the second moment of up to 30 bright, isolated,
    unclipped stars; 3 px when none qualifies."""
    sub = img - _sky_map(img)
    yy, xx = np.mgrid[-7:8, -7:8].astype(float)
    vals = []
    for s in stars:
        if s.peak >= saturation or any(
                o is not s and math.hypot(o.x - s.x, o.y - s.y) < 10 for o in stars):
            continue
        x0, y0 = int(round(s.x)), int(round(s.y))
        cut = sub[y0 - 7:y0 + 8, x0 - 7:x0 + 8]
        if cut.shape != xx.shape:
            continue
        r2 = (xx - (s.x - x0)) ** 2 + (yy - (s.y - y0)) ** 2
        w = np.clip(cut, 0, None) * (r2 <= 36)
        if w.sum() > 0:
            vals.append(2.3548 * math.sqrt((w * r2).sum() / (2 * w.sum())))
        if len(vals) >= 30:
            break
    return float(np.median(vals)) if vals else 3.0


# ─────────────────────────────────────────────────────────────────────────────
# Comparison-star catalogues: APASS DR9 (VizieR mirrors), then AAVSO VSP
# ─────────────────────────────────────────────────────────────────────────────

VIZIER_MIRRORS = ("https://vizier.cds.unistra.fr", "https://vizier.cfa.harvard.edu",
                  "https://vizier.nao.ac.jp")
VSP_URL = "https://apps.aavso.org/vsp/api/chart/"
#: VSP refuses a maglimit fainter than 12 above a 180′ chart.
VSP_MAX_FOV = 180.0
TIMEOUT = (5.0, 20.0)     # connect, read (s)


def _sexa(text: str, hours: bool) -> float:
    s = text.strip()
    sign = -1.0 if s.startswith("-") else 1.0
    h, m, sec = (abs(float(v)) for v in s.lstrip("+-").split(":"))
    return sign * (h + m / 60 + sec / 3600) * (15 if hours else 1)


def apass_stars(ra: float, dec: float, radius_deg: float, vmin: float, vmax: float,
                on_log: Log = None) -> list[dict]:
    """APASS DR9 stars with e_V < 0.05 and vmin ≤ V ≤ vmax, from the first
    VizieR mirror that answers. Raises RuntimeError when none does."""
    import requests
    params = {"-source": "II/336/apass9", "-c": f"{ra:.6f} {dec:+.6f}",
              "-c.rm": f"{radius_deg * 60:.2f}", "-out": "RAJ2000,DEJ2000,Vmag,e_Vmag",
              "Vmag": f"{vmin:.2f}..{vmax:.2f}", "e_Vmag": "<0.05",
              "-out.max": "300", "-sort": "_r"}
    for host in VIZIER_MIRRORS:
        try:
            r = requests.get(host + "/viz-bin/asu-tsv", params=params, timeout=TIMEOUT)
            r.raise_for_status()
        except requests.RequestException as e:
            _log(on_log, f"  {host}: {type(e).__name__}")
            continue
        if "RAJ2000" not in r.text:          # an error page, not a table
            _log(on_log, f"  {host}: no table in the answer")
            continue
        rows = []
        for line in r.text.splitlines():
            f = line.split("\t")
            try:
                rows.append({"ra": float(f[0]), "dec": float(f[1]), "vmag": float(f[2]),
                             "e_vmag": float(f[3]), "name": ""})
            except (ValueError, IndexError):
                continue
        _log(on_log, f"  APASS DR9 from {host}: {len(rows)} stars")
        return rows
    raise RuntimeError("no VizieR mirror answered")


def vsp_stars(ra: float, dec: float, radius_deg: float, vmax: float,
              on_log: Log = None) -> list[dict]:
    """AAVSO VSP sequence stars with a V magnitude, within radius_deg."""
    import requests
    fov = min(2 * radius_deg * 60, VSP_MAX_FOV)
    if fov >= VSP_MAX_FOV:
        vmax = min(vmax, 12.0)
    r = requests.get(VSP_URL, params={"format": "json", "ra": f"{ra:.6f}",
                                      "dec": f"{dec:+.6f}", "fov": f"{fov:.0f}",
                                      "maglimit": f"{vmax:.1f}"}, timeout=TIMEOUT)
    r.raise_for_status()
    rows = []
    for p in r.json().get("photometry") or []:
        v = next((b for b in p.get("bands") or [] if b.get("band") == "V"), None)
        if not v or v.get("mag") is None:
            continue
        s_ra, s_dec = _sexa(str(p["ra"]), True), _sexa(str(p["dec"]), False)
        if math.hypot((s_ra - ra) * math.cos(math.radians(dec)), s_dec - dec) > radius_deg:
            continue
        rows.append({"ra": s_ra, "dec": s_dec, "vmag": float(v["mag"]),
                     "e_vmag": v.get("error"), "name": p.get("auid") or ""})
    _log(on_log, f"  AAVSO VSP: {len(rows)} stars")
    return rows


def fetch_comps(ra: float, dec: float, mag_guess: float, *, radius_deg: float,
                n: int, dvmag: float, on_log: Log = None) -> tuple[list[dict], str]:
    """Up to n catalogue stars within ±dvmag of mag_guess (V error < 0.05 where
    known), closest in magnitude first, and the catalogue used."""
    vmin, vmax = mag_guess - dvmag, mag_guess + dvmag
    _log(on_log, "Comparison stars from the catalogue:")
    rows, source = [], ""
    try:
        rows, source = apass_stars(ra, dec, radius_deg, vmin, vmax, on_log), "APASS DR9"
    except Exception as e:  # noqa: BLE001 — try the other catalogue
        _log(on_log, f"  APASS: {e}")
    if len(rows) < 3:
        try:
            rows, source = vsp_stars(ra, dec, radius_deg, vmax, on_log), "AAVSO VSP"
        except Exception as e:  # noqa: BLE001
            _log(on_log, f"  AAVSO VSP: {e}")
    keep = [r for r in rows if vmin <= r["vmag"] <= vmax
            and (r.get("e_vmag") is None or float(r["e_vmag"]) < 0.05)]
    keep.sort(key=lambda r: abs(r["vmag"] - mag_guess))
    return keep[:n], source


# ─────────────────────────────────────────────────────────────────────────────
# Image
# ─────────────────────────────────────────────────────────────────────────────

def _bin_wcs(hdr: dict) -> dict:
    """The WCS of an image binned 2×2 (pixel (1,1)-(2,2) → pixel 1)."""
    out = dict(hdr)
    for k in ("CRPIX1", "CRPIX2"):
        if k in hdr:
            out[k] = (float(hdr[k]) - 0.5) / 2 + 0.5
    for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2"):
        if k in hdr:
            out[k] = float(hdr[k]) * 2
    for k in ("NAXIS1", "NAXIS2"):
        if k in hdr:
            out[k] = int(hdr[k]) // 2
    return out


def load_green(path: Path) -> tuple[np.ndarray, dict, str]:
    """The green channel of *path*, its header (WCS matching the returned
    pixels) and how it was taken."""
    img, hdr = read_fits_image(path)
    if int(hdr.get("NAXIS", 2)) >= 3 and int(hdr.get("NAXIS3", 1)) >= 3:
        img, hdr = read_fits_image(path, plane=1)
        return img, hdr, "green plane of an RGB image"
    return green_of(img, hdr)


def green_of(img: np.ndarray, hdr: dict) -> tuple[np.ndarray, dict, str]:
    """The green channel of a 2-D image, or of (planes, rows, cols) data as
    Siril hands it over, with its header and how it was taken."""
    if img.ndim == 3:
        if img.shape[0] >= 3:
            return img[1], hdr, "green plane of an RGB image"
        img = img[0]
    pat = str(hdr.get("BAYERPAT", "")).strip()
    if pat:
        cell = green_mask(pat, int(hdr.get("XBAYROFF", 0) or 0),
                           int(hdr.get("YBAYROFF", 0) or 0))
        if cell is None:
            raise ValueError(f"unknown Bayer pattern {pat!r}")
        ny, nx = (img.shape[0] // 2) * 2, (img.shape[1] // 2) * 2
        img = img[:ny, :nx]
        cells = img.reshape(ny // 2, 2, nx // 2, 2).transpose(0, 2, 1, 3)
        green = cells[:, :, cell].mean(axis=2)
        return green, _bin_wcs(hdr), f"Bayer {pat}: (G1+G2)/2, binned 2×2"
    return img, hdr, "mono image (taken as the green channel)"


def has_wcs(hdr: dict) -> bool:
    return "CRVAL1" in hdr and ("CD1_1" in hdr or "CDELT1" in hdr)


def plate_scale(hdr: dict) -> Optional[float]:
    """Arcsec per pixel from the WCS, None without one."""
    try:
        if "CD1_1" in hdr:
            det = (float(hdr["CD1_1"]) * float(hdr["CD2_2"])
                   - float(hdr["CD1_2"]) * float(hdr["CD2_1"]))
        else:
            det = float(hdr["CDELT1"]) * float(hdr["CDELT2"])
    except (KeyError, ValueError):
        return None
    return math.sqrt(abs(det)) * 3600 if det else None


def saturation_level(img: np.ndarray, hdr: dict,
                     override: Optional[float] = None) -> float:
    """Pixel value from which a star counts as clipped.

    An explicit override wins; else 98 % of a plateau of the image maximum
    (several pixels at the same top value: clipped stars of a stack); else
    99 % of the header's SATURATE/DATAMAX; else no limit.
    """
    if override:
        return float(override)
    top = float(np.nanmax(img))
    if top > 0 and int(np.count_nonzero(img >= top * 0.999)) >= 4:
        return 0.98 * top
    for key in ("SATURATE", "DATAMAX"):
        try:
            v = float(hdr.get(key))
        except (TypeError, ValueError):
            continue
        if v > 0:
            return 0.99 * v
    return math.inf


def _num(hdr: dict, *keys: str) -> float:
    for k in keys:
        try:
            v = float(hdr.get(k) or 0)
        except (TypeError, ValueError):
            continue
        if v > 0:
            return v
    return 0.0


def mid_exposure(hdr: dict) -> tuple[Optional[float], str]:
    """JD (UT) of the middle of the exposure, and how it was found.

    A Seestar stack (STACKCNT and TOTALEXP in the header) has DATE-OBS = the
    time the stack was written, i.e. the END of the run, and EXPTIME = one
    frame. Its middle is taken as DATE-OBS − TOTALEXP/2: right when no frame
    was dropped, otherwise somewhat too late. Any other image: DATE-OBS (its
    start) + EXPTIME/2."""
    jd = dateobs_to_jd(str(hdr.get("DATE-OBS", "")))
    if jd is None:
        return None, ""
    total = _num(hdr, "TOTALEXP")
    if total and _num(hdr, "STACKCNT"):
        return (jd - total / 2 / 86400,
                "Seestar stack: DATE-OBS (end) − TOTALEXP/2, approximate if frames were dropped")
    return jd + _num(hdr, "EXPTIME", "EXPOSURE") / 2 / 86400, "DATE-OBS + EXPTIME/2"


def mid_exposure_jd(hdr: dict) -> Optional[float]:
    """JD (UT) of the middle of the exposure: see mid_exposure."""
    return mid_exposure(hdr)[0]


def jd_to_ut(jd: float) -> _dt.datetime:
    return _dt.datetime(2000, 1, 1, 12) + _dt.timedelta(days=jd - 2451545.0)


# ─────────────────────────────────────────────────────────────────────────────
# JPL Horizons
# ─────────────────────────────────────────────────────────────────────────────

def horizons_command(designation: str) -> str:
    """Horizons COMMAND for a comet: its designation alone, newest apparition,
    no fragments. "12P/Pons-Brooks" → "DES=12P;CAP;NOFRAG"; "C/2025 A6
    (Lemmon)" → "DES=C/2025 A6;CAP;NOFRAG". A string already holding ';' or
    "DES=" is passed as it is."""
    d = designation.strip()
    if ";" in d or d.upper().startswith("DES="):
        return d
    d = re.sub(r"\s*\(.*\)\s*$", "", d)
    m = re.match(r"^(\d+[PI])(/.*)?$", d, re.I)
    if m:
        d = m.group(1).upper()
    return f"DES={d};CAP;NOFRAG"


def parse_horizons(result: str) -> tuple[float, float]:
    """RA, Dec (deg) of the first row between $$SOE and $$EOE of a Horizons
    CSV answer with ANG_FORMAT=DEG and QUANTITIES=1."""
    m = re.search(r"\$\$SOE\s*\n(.*?)\n", result)
    if not m:
        lines = [ln for ln in result.splitlines() if ln.strip()][:12]
        raise ValueError("Horizons gave no ephemeris:\n  " + "\n  ".join(lines))
    vals = []
    for f in m.group(1).split(",")[1:]:
        try:
            vals.append(float(f))
        except ValueError:
            continue
    if len(vals) < 2:
        raise ValueError(f"Horizons row not understood: {m.group(1)!r}")
    return vals[0], vals[1]


def horizons_radec(designation: str, jd: float, *,
                   site: Optional[tuple[float, float, float]] = None,
                   timeout: float = 30.0) -> tuple[float, float]:
    """Astrometric RA, Dec (deg, ICRF) of a comet at *jd* (UT), from JPL
    Horizons. *site* = (east longitude °, latitude °, altitude km) for a
    topocentric position, else geocentric."""
    import requests
    params = {
        "format": "json",
        "COMMAND": f"'{horizons_command(designation)}'",
        "EPHEM_TYPE": "OBSERVER",
        "TLIST": f"'{jd:.6f}'",
        "QUANTITIES": "'1'",
        "ANG_FORMAT": "DEG",
        "CSV_FORMAT": "YES",
        "OBJ_DATA": "NO",
    }
    if site:
        params.update(CENTER="'coord@399'", COORD_TYPE="GEODETIC",
                      SITE_COORD=f"'{site[0]:.4f},{site[1]:.4f},{site[2]:.3f}'")
    else:
        params["CENTER"] = "'500@399'"
    r = requests.get(HORIZONS_URL, params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise ValueError(f"Horizons: {data['error']}")
    return parse_horizons(data.get("result", ""))


def header_site(hdr: dict) -> Optional[tuple[float, float, float]]:
    """(east longitude °, latitude °, altitude km) from SITELONG/SITELAT
    (decimal degrees or "dd mm ss"), None when absent."""
    def deg(v) -> Optional[float]:
        if v is None or v == "":
            return None
        if isinstance(v, (int, float)):
            return float(v)
        parts = [float(p) for p in re.split(r"[\s:]+", str(v).strip()) if p]
        if not parts:
            return None
        sign = -1 if str(v).strip().startswith("-") else 1
        a = [abs(p) for p in parts] + [0, 0]
        return sign * (a[0] + a[1] / 60 + a[2] / 3600)
    try:
        lon, lat = deg(hdr.get("SITELONG")), deg(hdr.get("SITELAT"))
        alt = float(hdr.get("SITEELEV", 0) or 0) / 1000
    except (TypeError, ValueError):
        return None
    if lon is None or lat is None:
        return None
    return lon, lat, alt


# ─────────────────────────────────────────────────────────────────────────────
# Measurement
# ─────────────────────────────────────────────────────────────────────────────

def _fits_to_np(fx: float, fy: float) -> tuple[float, float]:
    return fx - 1.0, fy - 1.0


def centre_on_peak(img: np.ndarray, x: float, y: float,
                   search: float = CENTRE_SEARCH) -> tuple[float, float]:
    """The brightest point of the smoothed image within *search* px of (x, y),
    refined by a centroid of its inner pixels."""
    ny, nx = img.shape
    half = int(math.ceil(search)) + 3
    x0, y0 = int(round(x)), int(round(y))
    ys, ye = max(0, y0 - half), min(ny, y0 + half + 1)
    xs, xe = max(0, x0 - half), min(nx, x0 + half + 1)
    cut = img[ys:ye, xs:xe].astype(float)
    if cut.size == 0:
        return x, y
    p = np.pad(cut, 2, mode="edge")
    sm = sum(p[dy:dy + cut.shape[0], dx:dx + cut.shape[1]]
             for dy in range(5) for dx in range(5)) / 25.0
    yy, xx = np.mgrid[ys:ye, xs:xe]
    sm[np.hypot(xx - x, yy - y) > search] = -np.inf
    j, i = np.unravel_index(int(np.argmax(sm)), sm.shape)
    py, px = ys + j, xs + i
    w = cut - np.median(cut)
    win = (np.hypot(xx - px, yy - py) <= 3) & (w > 0)
    if w[win].sum() > 0:
        return float((xx[win] * w[win]).sum() / w[win].sum()), \
               float((yy[win] * w[win]).sum() / w[win].sum())
    return float(px), float(py)


def _median_filter(a: np.ndarray, k: int) -> np.ndarray:
    """k×k running median (k odd), edges padded: takes stars out, keeps a
    coma or a trail wider than about k/2. Done in blocks of rows to keep the
    memory small."""
    h = k // 2
    win = np.lib.stride_tricks.sliding_window_view(np.pad(a, h, mode="edge"), (k, k))
    out = np.empty(a.shape)
    step = max(1, 2_000_000 // max(1, a.shape[1] * k * k))   # rows per block
    for r0 in range(0, a.shape[0], step):
        blk = win[r0:r0 + step]
        out[r0:r0 + step] = np.median(blk.reshape(blk.shape[0], blk.shape[1], k * k), axis=2)
    return out


def _connected(mask: np.ndarray, j: int, i: int) -> np.ndarray:
    """The part of *mask* connected (4-neighbour) to pixel (j, i)."""
    reg = np.zeros_like(mask)
    if not mask[j, i]:
        return reg
    reg[j, i] = True
    while True:
        g = reg.copy()
        g[1:] |= reg[:-1]; g[:-1] |= reg[1:]; g[:, 1:] |= reg[:, :-1]; g[:, :-1] |= reg[:, 1:]
        g &= mask
        if (g == reg).all():
            return reg
        reg = g


def centre_on_light(img: np.ndarray, x: float, y: float, fwhm: float,
                    radius: Optional[float] = None) -> tuple[float, float]:
    """The centre of the comet's light near (x, y): the centroid of its
    half-maximum region in the median-filtered image (stars taken out) — the
    pixels connected to the peak and brighter than halfway between the sky
    and the peak.

    Stacked on the stars, a moving comet is a trail whose brightest point can
    be anywhere along it; the half-maximum region spans the whole trail, so
    its centroid is the middle, where the aperture holds all of it with the
    smallest radius. For a round coma it is the brightest point. Gives (x, y)
    back when the comet hardly stands above the sky or its region reaches
    6 × radius (no comet, or a field too bright to tell)."""
    r_c = radius or max(8 * fwhm, 20.0)
    k = max(5, int(4 * fwhm) | 1)          # wide enough to take out bright stars
    ny, nx = img.shape
    half = int(math.ceil(6 * r_c))
    x0, y0 = int(round(x)), int(round(y))
    ys, ye = max(0, y0 - half), min(ny, y0 + half + 1)
    xs, xe = max(0, x0 - half), min(nx, x0 + half + 1)
    cut = img[ys:ye, xs:xe].astype(float)
    if cut.size == 0:
        return x, y
    sm = _median_filter(cut, k)
    yy, xx = np.mgrid[ys:ye, xs:xe].astype(float)
    r = np.hypot(xx - x, yy - y)
    ring = (r > 5 * r_c) & (r < 6 * r_c)
    if ring.sum() < 20:
        return float(x), float(y)
    sky, sig, _n = _clipped_sky(sm[ring])
    near = np.where(r <= r_c, sm, -np.inf)
    j, i = np.unravel_index(int(np.argmax(near)), near.shape)
    peak = sm[j, i]
    if not peak - sky > 5 * max(sig, 1e-9):
        return float(x), float(y)
    reg = _connected(sm > sky + 0.5 * (peak - sky), j, i)
    if (r[reg] > 5 * r_c).any():
        return float(x), float(y)
    w = (sm - sky) * reg
    return float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())


def _clipped_sky(values: np.ndarray, nsig: float = 3.0, iters: int = 5
                 ) -> tuple[float, float, int]:
    """Sky level and σ of sky pixels, stars clipped, and how many were kept.

    The level is the MEAN of the pixels kept, not their median: a Seestar
    stack holds integers, so a median is rounded to a whole ADU, and over a
    large aperture half an ADU is a lot of light (29P, 2026-12-18: 0.5 ADU
    over a 3′–4′ ring ≈ 40 % of the comet's flux)."""
    v = values[np.isfinite(values)]
    for _ in range(iters):
        if v.size < 10:
            break
        med = float(np.median(v))
        sig = _mad_sigma(v) or float(np.std(v))
        if sig <= 0:
            break
        keep = np.abs(v - med) <= nsig * sig
        if keep.all():
            break
        v = v[keep]
    if v.size == 0:
        return math.nan, math.nan, 0
    return float(np.mean(v)), (_mad_sigma(v) or float(np.std(v))), int(v.size)


def star_flux(img: np.ndarray, x: float, y: float, r_ap: float,
              r_in: float, r_out: float) -> tuple[float, float, int]:
    """Background-subtracted flux in a circle, the local sky σ and how many
    pixels the aperture holds. NaN when the annulus leaves the image."""
    ny, nx = img.shape
    half = int(math.ceil(r_out)) + 1
    x0, y0 = int(round(x)), int(round(y))
    if not (half <= x0 < nx - half and half <= y0 < ny - half):
        return math.nan, math.nan, 0
    cut = img[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1]
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    r = np.hypot(xx - (x - x0), yy - (y - y0))
    sky, sig, _n = _clipped_sky(cut[(r >= r_in) & (r <= r_out)])
    ap = r <= r_ap
    return float(cut[ap].sum() - sky * ap.sum()), sig, int(ap.sum())


@dataclass
class GrowthPoint:
    radius_px: float
    radius_arcsec: Optional[float]
    flux: float            # comet only: sky and field stars taken out
    flux_err: float
    stars_flux: float      # flux of the field stars taken out
    n_stars: int
    mag: Optional[float] = None
    mag_err: Optional[float] = None
    n_clipped: int = 0     # clipped stars inside: not used for m1


@dataclass
class FieldStar:
    x: float
    y: float
    flux: float


def _edge_share(inside_by: float, fwhm: float) -> float:
    """Share of a Gaussian star's light inside a large circle when its centre
    is *inside_by* px inside the edge (negative: outside)."""
    return 0.5 * (1 + math.erf(inside_by / (fwhm / 2.3548) / math.sqrt(2)))


def growth_curve(img: np.ndarray, x: float, y: float, radii: Sequence[float],
                 fwhm: float, stars: Sequence, *, plate: Optional[float] = None,
                 sky_annulus: Optional[tuple[float, float]] = None,
                 saturation: float = math.inf, apcorr: float = 1.0
                 ) -> tuple[list[GrowthPoint], tuple[float, float, float, float],
                            list[FieldStar]]:
    """Comet flux within each radius around (x, y).

    The sky is the sigma-clipped median of one annulus outside the largest
    radius. Field stars (*stars*, from detect_stars) inside an aperture but
    further than NUCLEUS_FWHM × FWHM from the centre are measured with their
    own small aperture and local sky, and their flux is taken out. A clipped
    star cannot be taken out: the radii that reach it are marked (n_clipped).

    Returns the points, (sky, sky σ, r_in, r_out) and the field stars.
    """
    radii = sorted(float(r) for r in radii)
    r_max = radii[-1]
    if sky_annulus:
        r_in, r_out = sky_annulus
    else:
        r_in = SKY_INNER_FACTOR * r_max
        r_out = r_in + max(SKY_MIN_WIDTH, SKY_WIDTH_FACTOR * r_max)
    ny, nx = img.shape
    half = int(math.ceil(r_out)) + 1
    ys, ye = max(0, int(y) - half), min(ny, int(y) + half + 2)
    xs, xe = max(0, int(x) - half), min(nx, int(x) + half + 2)
    cut = img[ys:ye, xs:xe]
    yy, xx = np.mgrid[ys:ye, xs:xe]
    r = np.hypot(xx - x, yy - y)
    sky_mask = (r >= r_in) & (r <= r_out)
    sky, sky_sig, n_sky = _clipped_sky(cut[sky_mask])
    if n_sky < 50:
        raise ValueError("the sky annulus is (almost) outside the image: "
                         "use smaller radii")

    # clipped stars cannot be measured: radii that reach them are marked
    clipped = [math.hypot(s.x - x, s.y - y) for s in stars if s.peak >= saturation]
    clipped = [d for d in clipped if d >= NUCLEUS_FWHM * fwhm]

    # field stars inside the largest aperture, away from the nucleus
    field: list[FieldStar] = []
    s_ap, s_in, s_out = 1.5 * fwhm, 2.5 * fwhm, 4.0 * fwhm
    for s in sorted(stars, key=lambda s: -s.flux):
        d = math.hypot(s.x - x, s.y - y)
        if d > r_max + s_ap or d < NUCLEUS_FWHM * fwhm:
            continue
        if any(math.hypot(s.x - o.x, s.y - o.y) < s_in for o in field):
            continue    # a second peak of a star already taken
        f, sig, n = star_flux(img, s.x, s.y, s_ap, s_in, s_out)
        if not (math.isfinite(f) and f > FIELD_STAR_SNR * sig * math.sqrt(max(1, n))):
            continue
        # a star stands out of its own local sky (the coma around it) and has
        # its light in the core; a noise peak on the curved coma leaves a
        # diffuse excess instead
        core, _s, _n = star_flux(img, s.x, s.y, fwhm, s_in, s_out)
        if core >= FIELD_STAR_CORE_SHARE * f:
            field.append(FieldStar(s.x, s.y, f * apcorr))

    points = []
    for rad in radii:
        if not (rad <= x <= nx - 1 - rad and rad <= y <= ny - 1 - rad):
            raise ValueError(f"the {rad:.0f} px aperture runs off the image")
        ap = r <= rad
        n_ap = int(ap.sum())
        raw = float(cut[ap].sum() - sky * n_ap)
        # a star on the edge of the aperture has only part of its light in
        # it: that part, for a Gaussian star cut by a (locally straight) edge
        share = [(s, _edge_share(rad - math.hypot(s.x - x, s.y - y), fwhm)) for s in field]
        inside = [s for s, f in share if f >= 0.5]
        sflux = float(sum(s.flux * f for s, f in share))
        flux = raw - sflux
        # sky noise in the aperture + uncertainty of the sky level
        err = math.sqrt(n_ap * sky_sig ** 2 * (1 + n_ap / max(1, n_sky)))
        points.append(GrowthPoint(rad, rad * plate if plate else None, flux, err,
                                  sflux, len(inside),
                                  n_clipped=sum(d <= rad + 2 * fwhm for d in clipped)))
    return points, (sky, sky_sig, r_in, r_out), field


def field_star_apcorr(img: np.ndarray, stars: Sequence, fwhm: float,
                      saturation: float, avoid: tuple[float, float, float]) -> float:
    """Factor from a field star's flux in 1.5 FWHM (what growth_curve can
    measure on the coma) to its total flux (in COMP_AP_FWHM), the median of
    up to 40 bright, isolated, unclipped stars away from the comet. Star
    images have wings beyond a Gaussian core; without this the comet keeps
    a little of every star in its aperture."""
    r_big = max(4.0, COMP_AP_FWHM * fwhm)
    r_in, r_out = COMP_SKY_FWHM[0] * fwhm, COMP_SKY_FWHM[1] * fwhm
    r_in, r_out = max(r_in, r_big + 2), max(r_out, r_big + 7)
    ratios = []
    for s in stars:
        if s.peak >= saturation or math.hypot(s.x - avoid[0], s.y - avoid[1]) < avoid[2]:
            continue
        if any(o is not s and math.hypot(o.x - s.x, o.y - s.y) < r_out for o in stars):
            continue
        small, _a, _b = star_flux(img, s.x, s.y, 1.5 * fwhm, r_in, r_out)
        big, sig, n = star_flux(img, s.x, s.y, r_big, r_in, r_out)
        if small > 0 and big > 50 * sig * math.sqrt(max(1, n)):
            ratios.append(big / small)
        if len(ratios) >= 40:
            break
    if len(ratios) < 5:
        return 1.0
    return float(min(1.5, max(1.0, np.median(ratios))))


def coma_edge(img: np.ndarray, x: float, y: float, fwhm: float, r_limit: float,
              step: float) -> tuple[list[float], list[tuple[float, float, float]]]:
    """Radius (px) where the coma has faded into the sky, from the radial
    profile: the clipped mean of rings *step* px wide. It is the inner edge of
    the first ring no brighter (within 2 σ) than the darker of the two rings
    after it — where the profile stops falling. Beyond it the sky may even
    brighten again (a stack's vignetting correction, a gradient), so the sky
    is best taken just there. Returns every such radius, innermost first (a
    flat stretch can come before the real edge), and the profile: (inner
    radius, level, σ of the level)."""
    ny, nx = img.shape
    half = int(math.ceil(r_limit)) + 1
    ys, ye = max(0, int(y) - half), min(ny, int(y) + half + 2)
    xs, xe = max(0, int(x) - half), min(nx, int(x) + half + 2)
    cut = img[ys:ye, xs:xe]
    yy, xx = np.mgrid[ys:ye, xs:xe]
    r = np.hypot(xx - x, yy - y)
    prof = []
    a = max(4 * fwhm, step)
    while a + step <= r_limit:
        lv, sig, n = _clipped_sky(cut[(r >= a) & (r < a + step)])
        if n >= 50:
            prof.append((a, lv, sig / math.sqrt(n)))
        a += step
    cands = []
    for k in range(len(prof) - 2):
        a, lv, e = prof[k]
        nxt = min(prof[k + 1][1], prof[k + 2][1])
        if lv - nxt < 2 * math.hypot(e, max(prof[k + 1][2], prof[k + 2][2])):
            if not cands or a - cands[-1] > 1.5 * step:   # one per flat stretch
                cands.append(a)
    return cands, prof


def _distinct(radii: Sequence[float], min_step: float = 0.05) -> list[float]:
    """Sorted radii without near-duplicates (closer than min_step × radius):
    two equal radii would count as two points of a plateau."""
    out: list[float] = []
    for r in sorted(radii):
        if not out or r - out[-1] > min_step * r:
            out.append(r)
    return out


def plateau_index(mags: Sequence[Optional[float]], step: float = PLATEAU_MAG
                  ) -> tuple[Optional[int], bool]:
    """Index of the radius where the growth curve has levelled off, and
    whether it has. The plateau is the first three radii in a row (None
    entries skipped) that agree within *step*; m1 is the middle one. Failing
    that, the last two radii when they agree. Otherwise (last index, False).
    """
    valid = [i for i, m in enumerate(mags) if m is not None]
    if not valid:
        return None, False
    tol = step + 1e-9
    for k in range(len(valid) - 2):
        win = [mags[i] for i in valid[k:k + 3]]
        if max(win) - min(win) <= tol:
            return valid[k + 1], True
    if len(valid) >= 2 and abs(mags[valid[-1]] - mags[valid[-2]]) <= tol:
        return valid[-1], True
    return valid[-1], False


def plateau_spread(mags: Sequence[Optional[float]], best: int) -> float:
    """How much the magnitude changes around *best* (its valid neighbours)."""
    near = [mags[i] for i in range(max(0, best - 1), min(len(mags), best + 2))
            if mags[i] is not None]
    return max(near) - min(near) if near else 0.0


@dataclass
class Comp:
    name: str
    ra: float
    dec: float
    vmag: float
    x: float = math.nan
    y: float = math.nan
    flux: float = math.nan
    peak: float = math.nan
    zp: float = math.nan
    status: str = ""      # "" = used; else why not


def measure_comps(img: np.ndarray, hdr: dict, cat: Sequence[dict], stars: Sequence,
                  fwhm: float, saturation: float,
                  avoid: Optional[tuple[float, float, float]] = None) -> list[Comp]:
    """Each catalogue star: matched to a detected star, measured, checked.

    *avoid* = (x, y, radius): stars in the comet's coma are not used.
    """
    r_ap = max(4.0, COMP_AP_FWHM * fwhm)
    r_in, r_out = (max(r_ap + 2, k * fwhm) for k in COMP_SKY_FWHM)
    r_out = max(r_out, r_in + 5)
    ny, nx = img.shape
    out = []
    for c in cat:
        name = str(c.get("auid") or c.get("name") or f"{c['ra']:.5f},{c['dec']:+.5f}")
        comp = Comp(name, float(c["ra"]), float(c["dec"]), float(c["vmag"]))
        out.append(comp)
        fx, fy = sky_to_pixel(comp.ra, comp.dec, hdr)
        if fx is None:
            comp.status = "no WCS position"
            continue
        x, y = _fits_to_np(fx, fy)
        if not (r_out < x < nx - r_out and r_out < y < ny - r_out):
            comp.status = "outside the frame"
            continue
        near = [s for s in stars if math.hypot(s.x - x, s.y - y) <= max(3.0, fwhm)]
        if not near:
            comp.status = "not detected at its catalogue position"
            continue
        s = min(near, key=lambda s: math.hypot(s.x - x, s.y - y))
        comp.x, comp.y = s.x, s.y
        if avoid and math.hypot(s.x - avoid[0], s.y - avoid[1]) < avoid[2]:
            comp.status = "inside the comet's sky annulus"
            continue
        x0, y0 = int(round(s.x)), int(round(s.y))
        comp.peak = float(np.nanmax(img[y0 - 2:y0 + 3, x0 - 2:x0 + 3]))
        if comp.peak >= saturation:
            comp.status = f"clipped (peak {comp.peak:.0f} ≥ {saturation:.0f})"
            continue
        f, _sig, _n = star_flux(img, s.x, s.y, r_ap, r_in, r_out)
        if not (math.isfinite(f) and f > 0):
            comp.status = "no flux"
            continue
        comp.flux = f
        crowd = [o for o in stars if o is not s
                 and math.hypot(o.x - s.x, o.y - s.y) <= r_out
                 and o.flux > CROWD_SHARE * f]
        if crowd:
            comp.status = "crowded (neighbour inside its sky annulus)"
            continue
        comp.zp = comp.vmag + 2.5 * math.log10(f)
    return out


def zero_point(comps: Sequence[Comp], clip: float = ZP_CLIP
               ) -> tuple[Optional[float], Optional[float]]:
    """Robust mean zero point of the usable comparison stars (outliers are
    marked in their status) and its standard error."""
    use = [c for c in comps if not c.status and math.isfinite(c.zp)]
    while len(use) >= 3:
        zps = np.array([c.zp for c in use])
        med = float(np.median(zps))
        sig = max(_mad_sigma(zps), 0.02)
        worst = max(use, key=lambda c: abs(c.zp - med))
        if abs(worst.zp - med) <= clip * sig:
            break
        worst.status = f"outlier ({worst.zp - med:+.2f} mag from the median)"
        use.remove(worst)
    if not use:
        return None, None
    zps = np.array([c.zp for c in use])
    zp = float(np.mean(zps))
    err = float(np.std(zps, ddof=1) / math.sqrt(len(zps))) if len(zps) > 1 else 0.1
    return zp, err


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CometResult:
    image: str               # file name or label, for the report
    channel: str
    jd: Optional[float]
    x: float
    y: float
    ra: Optional[float]
    dec: Optional[float]
    plate: Optional[float]
    fwhm: float
    saturation: float
    sky: tuple[float, float, float, float]
    growth: list[GrowthPoint]
    field: list[FieldStar]
    comps: list[Comp]
    zp: Optional[float]
    zp_err: Optional[float]
    comp_source: Optional[str]
    best: Optional[int]
    levelled: bool
    notes: list[str] = field(default_factory=list)
    img: Optional[np.ndarray] = field(default=None, repr=False)
    jd_how: str = ""         # how the mid time was found

    @property
    def m1(self) -> Optional[float]:
        if self.best is None:
            return None
        return self.growth[self.best].mag

    @property
    def m1_err(self) -> Optional[float]:
        """Noise and zero point, plus how much the magnitude changes between
        the chosen radius and its neighbours (the aperture's share)."""
        if self.best is None or self.growth[self.best].mag_err is None:
            return None
        return math.hypot(self.growth[self.best].mag_err,
                          plateau_spread(self.usable_mags(), self.best))

    def usable_mags(self) -> list[Optional[float]]:
        """Magnitudes of the growth curve, None where a clipped star is inside."""
        return [None if g.n_clipped else g.mag for g in self.growth]


def measure_comet(image: Path, **kw) -> CometResult:
    """measure_green() on the green channel of a FITS file."""
    img, hdr, channel = load_green(image)
    return measure_green(img, hdr, channel, str(image), **kw)


def siril_to_np(x: float, y: float, height: int) -> tuple[float, float]:
    """A pixel as Siril shows it (status bar, selection: x right, y down from
    the top) → numpy (column, row of the FITS data)."""
    return x, height - 1 - y


def np_to_siril(x: float, y: float, height: int) -> tuple[float, float]:
    """numpy pixel centre → Siril display coordinates (continuous, y down)."""
    return x + 0.5, height - (y + 0.5)


def measure_green(img: np.ndarray, hdr: dict, channel: str, label: str, *,
                  designation: Optional[str] = None,
                  radec: Optional[tuple[float, float]] = None,
                  xy_siril: Optional[tuple[float, float]] = None,
                  xy_np: Optional[tuple[float, float]] = None,
                  radii_px: Optional[Sequence[float]] = None,
                  radii_arcsec: Optional[Sequence[float]] = None,
                  sky_arcmin: Optional[tuple[float, float]] = None,
                  mag_guess: float = 11.0, saturation: Optional[float] = None,
                  comps: Optional[Sequence[dict]] = None,
                  on_log: Log = print) -> CometResult:
    """Measure the comet on a green image. Its position is the first given
    of: xy_np (numpy pixel), xy_siril (as Siril shows it), radec (deg),
    designation (JPL Horizons). *comps* replaces the catalogue query (rows
    with ra, dec, vmag)."""
    _log(on_log, f"Image: {Path(label).name}  {img.shape[1]}×{img.shape[0]} px — {channel}")
    wcs = has_wcs(hdr)
    plate = plate_scale(hdr) if wcs else None
    if plate:
        _log(on_log, f"WCS: {plate:.2f}″/px")
    else:
        _log(on_log, "No WCS in the header: plate solve the image first "
                     "(Siril: Tools → Astrometry → Image Plate Solver, then save)")
    jd, jd_how = mid_exposure(hdr)
    notes: list[str] = []

    # ── where the comet is ──
    if xy_np:
        x, y = xy_np
        how = f"pixel {x + 1:.0f}, {y + 1:.0f} (FITS)"
    elif xy_siril:
        x, y = siril_to_np(xy_siril[0], xy_siril[1], img.shape[0])
        how = f"Siril pixel {xy_siril[0]:.0f}, {xy_siril[1]:.0f}"
    else:
        if not wcs:
            raise ValueError("placing the comet by name or RA/Dec needs a WCS: "
                             "plate solve the image, or mark the comet with a "
                             "selection in Siril (or --xy)")
        if designation and not radec:
            if jd is None:
                raise ValueError("no DATE-OBS in the header: give --radec or --xy")
            site = header_site(hdr)
            radec = horizons_radec(designation, jd, site=site)
            how = (f"JPL Horizons '{designation}' at JD {jd:.5f} "
                   f"({'topocentric' if site else 'geocentric'})")
        elif radec:
            how = f"RA {radec[0]:.5f} Dec {radec[1]:+.5f}"
        else:
            raise ValueError("no comet position: give its designation, or mark it "
                             "with a selection in Siril (--radec/--xy on the command line)")
        fx, fy = sky_to_pixel(radec[0], radec[1], hdr)
        if fx is None:
            raise ValueError("the comet's position cannot be projected with this WCS")
        x, y = _fits_to_np(fx, fy)
    ny, nx = img.shape
    if not (0 <= x < nx and 0 <= y < ny):
        raise ValueError(f"the comet ({how}) falls outside the image "
                         f"(pixel {x + 1:.0f}, {y + 1:.0f})")
    cx, cy = centre_on_peak(img, x, y)
    _log(on_log, f"Comet: {how} → centred on pixel {cx + 1:.1f}, {cy + 1:.1f} "
                 f"(moved {math.hypot(cx - x, cy - y):.1f} px)")
    ra = dec = None
    if wcs:
        ra, dec = pixel_to_sky(cx + 1, cy + 1, hdr)

    # ── stars, FWHM, saturation ──
    stars = detect_stars(img)
    sat = saturation_level(img, hdr, saturation)
    fwhm = estimate_fwhm(img, stars, sat)
    _log(on_log, f"Stars: {len(stars)} detected, FWHM {fwhm:.1f} px; clipped from "
                 + (f"{sat:.0f}" if math.isfinite(sat) else "— (no plateau found)"))
    lx, ly = centre_on_light(img, cx, cy, fwhm)
    if math.hypot(lx - cx, ly - cy) >= 1.0:
        _log(on_log, f"Comet: centre of its light at pixel {lx + 1:.1f}, {ly + 1:.1f} "
                     f"({math.hypot(lx - cx, ly - cy):.0f} px from the brightest point: "
                     "a trailed or lopsided coma) — apertures centred there")
        cx, cy = lx, ly
        if wcs:
            ra, dec = pixel_to_sky(cx + 1, cy + 1, hdr)

    # ── growth curve ──
    if radii_px:
        radii = sorted(float(r) for r in radii_px)
    else:
        arc = radii_arcsec or DEFAULT_RADII_ARCSEC
        if plate:
            radii = sorted(float(r) / plate for r in arc)
        else:
            radii = [5, 8, 12, 16, 20, 25, 30, 40, 50, 60]
    edge = min(cx, cy, nx - 1 - cx, ny - 1 - cy)
    apcorr_cache: dict = {}

    def _growth(sky_px, radii):
        r_far = sky_px[1] if sky_px else \
            SKY_INNER_FACTOR * radii[-1] + max(SKY_MIN_WIDTH, SKY_WIDTH_FACTOR * radii[-1])
        if "k" not in apcorr_cache:
            apcorr_cache["k"] = field_star_apcorr(img, stars, fwhm, sat, (cx, cy, r_far))
            _log(on_log, f"Field stars in the coma: flux in 1.5 FWHM × "
                         f"{apcorr_cache['k']:.3f} (their wings, from stars away from "
                         "the comet)")
        return growth_curve(img, cx, cy, radii, fwhm, stars, plate=plate,
                            sky_annulus=sky_px, saturation=sat, apcorr=apcorr_cache["k"])

    def _fmt_r(px: float) -> str:
        return f"{px * plate / 60:.1f}′" if plate else f"{px:.0f} px"

    growth = None
    if not sky_arcmin and not radii_px and not radii_arcsec:
        # The annulus goes where the coma fades into the sky. A flat stretch
        # of the profile can come before the real edge (a faint outer coma,
        # an uneven background): while the growth curve still brightens at
        # its largest radius, the next candidate further out is tried.
        step = max(10.0, 15.0 / plate) if plate else 10.0
        cands, _prof = coma_edge(img, cx, cy, fwhm, 0.9 * edge, step)
        tried = 0
        first = None
        levelled_at = None
        for r_edge in cands:
            r_in = max(r_edge, 6 * fwhm)
            sky_try = (r_in, r_in + max(SKY_MIN_WIDTH, 0.4 * r_in))
            if sky_try[1] >= edge or tried >= MAX_EDGE_TRIES:
                break
            tried += 1
            radii_try = _distinct(sorted({r for r in radii if r < 0.7 * r_in}
                                         | {f * r_in for f in (0.7, 0.8, 0.9, 1.0)}))
            g_try, s_try, f_try = _growth(sky_try, radii_try)
            inst = [None if (g.n_clipped or g.flux <= 0) else -2.5 * math.log10(g.flux)
                    for g in g_try]
            _b, lev = plateau_index(inst)
            growth, sky, field_stars, radii, sky_px = g_try, s_try, f_try, radii_try, sky_try
            first = first or (growth, sky, field_stars, radii, sky_px)
            _log(on_log, f"Coma edge candidate {_fmt_r(r_edge)}: growth curve "
                         + ("levelled" if lev else "not levelled — trying further out"))
            if lev:
                levelled_at = r_edge
                break
        if levelled_at is None and first is not None:
            # none levelled: the innermost edge, closest to the coma
            growth, sky, field_stars, radii, sky_px = first
        if growth is None:
            _log(on_log, "Radial profile: no edge of the coma found — sky annulus "
                         "outside the largest aperture")
        else:
            _log(on_log, f"Sky annulus {_fmt_r(sky_px[0])}–{_fmt_r(sky_px[1])}, "
                         "where the coma fades into the sky")
    if growth is None:
        sky_px = None
        if sky_arcmin:
            if not plate:
                raise ValueError("a sky annulus in arcmin needs a WCS (plate solve the image)")
            sky_px = (min(sky_arcmin) * 60 / plate, max(sky_arcmin) * 60 / plate)
            if sky_px[1] >= edge:
                raise ValueError(f"the sky annulus ({sky_arcmin[0]:g}′–{sky_arcmin[1]:g}′ = "
                                 f"{sky_px[0]:.0f}–{sky_px[1]:.0f} px) leaves the image: the "
                                 f"comet is {edge * plate / 60:.1f}′ from the edge")
            fits = [r for r in radii if r < sky_px[0]]
            if len(fits) < len(radii):
                notes.append(f"radii from {radii[len(fits)]:.0f} px dropped: inside the "
                             "sky annulus")
        else:
            fits = [r for r in radii
                    if SKY_INNER_FACTOR * r + max(SKY_MIN_WIDTH, SKY_WIDTH_FACTOR * r) < edge]
            if len(fits) < len(radii):
                notes.append(f"radii above {fits[-1] if fits else 0:.0f} px dropped: their "
                             "sky annulus would leave the image")
        radii = [r for r in fits if r >= 2]
        if not radii:
            raise ValueError("the comet is too close to the edge for any aperture")
        growth, sky, field_stars = _growth(sky_px, radii)

    # ── comparison stars and zero point ──
    comp_source = None
    comp_list: list[Comp] = []
    zp = zp_err = None
    if wcs:
        if comps is None:
            half_deg = min(nx, ny) / 2 * (plate or 1) / 3600
            rows, comp_source = fetch_comps(
                ra, dec, mag_guess, radius_deg=max(0.1, half_deg), n=N_COMPS,
                dvmag=COMP_DVMAG, on_log=on_log)
        else:
            rows, comp_source = list(comps), "given"
        comp_list = measure_comps(img, hdr, rows, stars, fwhm, sat,
                                  avoid=(cx, cy, sky[3]))
        zp, zp_err = zero_point(comp_list)
        used = [c for c in comp_list if not c.status]
        _log(on_log, f"Comparison stars: {len(used)} of {len(comp_list)} used"
                     + (f" ({comp_source})" if comp_source else ""))
        for c in comp_list:
            if c.status:
                _log(on_log, f"  {c.name} V {c.vmag:.2f}: not used — {c.status}")
        if zp is None:
            notes.append("no usable comparison star: only instrumental magnitudes")
        elif len(used) < 3:
            notes.append(f"only {len(used)} comparison star(s): zero point uncertain")

    for g in growth:
        if g.flux > 0:
            inst = -2.5 * math.log10(g.flux)
            rel = g.flux_err / g.flux
            g.mag = (zp + inst) if zp is not None else inst
            e = 1.0857 * rel
            g.mag_err = math.hypot(e, zp_err or 0.0)
    first_clipped = next((g for g in growth if g.n_clipped), None)
    if first_clipped:
        notes.append(f"from {first_clipped.radius_px:.0f} px the aperture reaches a "
                     "clipped star, which cannot be taken out: those radii are not "
                     "used for m1")
    usable = [None if g.n_clipped else g.mag for g in growth]
    best, levelled = plateau_index(usable)
    if best is not None and not levelled:
        valid = [i for i, m in enumerate(usable) if m is not None]
        brightest = min(valid, key=lambda i: usable[i])
        turns = any(usable[i] - usable[brightest] > TURN_FAINT_MAG
                    for i in valid if i > brightest)
        best = brightest
        sky_txt = (f"{sky[2] * plate / 60:.1f}′–{sky[3] * plate / 60:.1f}′" if plate
                   else f"{sky[2]:.0f}–{sky[3]:.0f} px")
        still = brightest == valid[-1]
        spread = max(usable[i] for i in valid if i >= max(0, brightest - 1)) - usable[brightest]
        if not still and not turns:
            notes.append("NOT LEVELLED (roughly): the growth curve is nearly flat near "
                         f"its brightest point but wavers by {spread:.2f} mag, more than "
                         f"{PLATEAU_MAG:g}: an uneven background or field stars. m1 is "
                         "the brightest point; its error includes the waver. If you ran "
                         "Background Extraction with RBF, measure the original image "
                         "instead: RBF can follow the outer coma.")
        elif turns:
            notes.append("NOT LEVELLED: the growth curve turns fainter at larger radii: "
                         f"the sky in the annulus ({sky_txt}) is brighter than under the "
                         "coma — coma light in the annulus, or an uneven background "
                         "(gradient, vignetting) at the level of a fraction of an ADU. m1 "
                         "is the brightest point and depends on the sky: treat it as "
                         "approximate. Remedies: a sky annulus further out, or remove "
                         "the gradient in Siril (Background Extraction, samples away "
                         "from the coma) and measure again.")
        else:
            notes.append("NOT LEVELLED: the comet still brightens at the largest radius "
                         "— the coma is larger than the apertures. m1 is a lower limit "
                         "of the brightness. Try larger radii (and a sky annulus further "
                         "out).")
    if best is not None and growth[best].n_stars:
        g = growth[best]
        notes.append(f"{g.n_stars} field star(s) inside the chosen aperture taken out "
                     f"(with them m1 would be "
                     f"{2.5 * math.log10(1 + g.stars_flux / g.flux):.2f} mag brighter)"
                     if g.flux > 0 else "field stars inside the aperture taken out")
    return CometResult(label, channel, jd, cx, cy, ra, dec, plate, fwhm, sat, sky,
                       growth, field_stars, comp_list, zp, zp_err, comp_source,
                       best, levelled, notes, img, jd_how)


# ─────────────────────────────────────────────────────────────────────────────
# Output
# ─────────────────────────────────────────────────────────────────────────────

def _fmt(v: Optional[float], f: str = ".2f") -> str:
    return "" if v is None or not math.isfinite(v) else format(v, f)


def write_outputs(res: CometResult, out: Path, name: str = "comet",
                  on_log: Log = print) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    files = []
    p = out / "comet_growth.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["radius_px", "radius_arcsec", "flux", "flux_err", "mag", "mag_err",
                    "field_stars_removed", "field_stars_flux", "clipped_stars", "chosen"])
        for i, g in enumerate(res.growth):
            w.writerow([f"{g.radius_px:.1f}", _fmt(g.radius_arcsec, ".1f"),
                        f"{g.flux:.1f}", f"{g.flux_err:.1f}", _fmt(g.mag, ".3f"),
                        _fmt(g.mag_err, ".3f"), g.n_stars, f"{g.stars_flux:.1f}", g.n_clipped,
                        "yes" if i == res.best else ""])
    files.append(p)
    p = out / "comet_comps.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "ra", "dec", "V", "x_fits", "y_fits", "flux", "peak",
                    "zero_point", "used", "note"])
        for c in res.comps:
            w.writerow([c.name, f"{c.ra:.6f}", f"{c.dec:+.6f}", f"{c.vmag:.3f}",
                        _fmt(c.x + 1, ".1f"), _fmt(c.y + 1, ".1f"), _fmt(c.flux, ".1f"),
                        _fmt(c.peak, ".0f"), _fmt(c.zp, ".3f"),
                        "yes" if not c.status else "no", c.status])
    files.append(p)
    p = out / "comet_result.txt"
    p.write_text(summary(res, name), encoding="utf-8")
    files.append(p)
    try:
        files.append(plot_apertures(res, out / "comet_apertures.png", name))
    except ImportError as e:
        _log(on_log, f"No plot: {e}")
    return files


def summary(res: CometResult, name: str = "comet") -> str:
    L = [f"# Comet photometry — {name}", f"Image      : {res.image}",
         f"Channel    : {res.channel}"]
    if res.jd:
        ut = jd_to_ut(res.jd)
        day = ut.day + (ut.hour + ut.minute / 60 + ut.second / 3600) / 24
        ut = ut.replace(microsecond=0) + _dt.timedelta(seconds=round(ut.microsecond / 1e6))
        L.append(f"Mid time   : {ut:%Y-%m-%d %H:%M:%S} UT  (JD {res.jd:.5f}, "
                 f"{ut:%Y %m} {day:.3f}; {res.jd_how or 'DATE-OBS + EXPTIME/2'})")
    L.append(f"Comet      : pixel {res.x + 1:.1f}, {res.y + 1:.1f} (FITS)"
             + (f"  RA {res.ra:.5f} Dec {res.dec:+.5f}" if res.ra is not None else ""))
    L.append(f"FWHM stars : {res.fwhm:.1f} px"
             + (f"  ({res.fwhm * res.plate:.1f}″)" if res.plate else ""))
    sky, sig, r_in, r_out = res.sky
    L.append(f"Sky        : annulus {r_in:.0f}–{r_out:.0f} px, level {sky:.1f}, σ {sig:.2f}")
    if res.zp is not None:
        used = [c for c in res.comps if not c.status]
        L.append(f"Zero point : {res.zp:.3f} ± {res.zp_err:.3f}  from {len(used)} "
                 f"comparison stars ({res.comp_source}, catalogue V)")
    L.append("")
    L.append("Growth curve (radius → magnitude):")
    for i, g in enumerate(res.growth):
        arc = f"{g.radius_arcsec / 60:5.2f}′" if g.radius_arcsec else ""
        L.append(f"  {g.radius_px:6.1f} px {arc:>7}  "
                 f"{_fmt(g.mag, '7.3f'):>7} ± {_fmt(g.mag_err, '.3f'):<5}"
                 f"{'  stars −' + str(g.n_stars) if g.n_stars else ''}"
                 f"{'  clipped star inside' if g.n_clipped else ''}"
                 f"{'   ← m1' if i == res.best else ''}")
    L.append("")
    if res.best is not None and res.m1 is not None:
        g = res.growth[res.best]
        kind = "G (≈V)" if res.zp is not None else "instrumental"
        L.append(f"m1 = {res.m1:.2f} ± {res.m1_err:.2f}  [{kind}]  aperture radius "
                 f"{g.radius_px:.0f} px"
                 + (f" = {g.radius_arcsec / 60:.2f}′ (coma diameter ≈ "
                    f"{2 * g.radius_arcsec / 60:.1f}′)" if g.radius_arcsec else ""))
    for n in res.notes:
        L.append(f"NOTE: {n}")
    return "\n".join(L) + "\n"


def plot_apertures(res: CometResult, path: Path, name: str = "comet") -> Path:
    """The comet with every aperture and the sky annulus, and the field with
    the comparison stars — to check them by eye."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    img = res.img
    sky, sig, r_in, r_out = res.sky
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 7))

    def stretch(a: np.ndarray) -> np.ndarray:
        s = max(sig, 1e-6)
        return np.arcsinh((a - sky) / (3 * s))

    half = int(r_out * 1.15) + 5
    x0, y0 = int(res.x), int(res.y)
    ys, ye = max(0, y0 - half), min(img.shape[0], y0 + half)
    xs, xe = max(0, x0 - half), min(img.shape[1], x0 + half)
    crop = stretch(img[ys:ye, xs:xe])
    a1.imshow(crop, origin="lower", cmap="gray", extent=(xs + .5, xe + .5, ys + .5, ye + .5),
              vmin=np.percentile(crop, 5), vmax=np.percentile(crop, 99.7))
    for i, g in enumerate(res.growth):
        chosen = i == res.best
        a1.add_patch(Circle((res.x + 1, res.y + 1), g.radius_px, fill=False,
                            color="red" if chosen else "yellow",
                            lw=1.6 if chosen else 0.5, alpha=1 if chosen else 0.5))
    for r in (r_in, r_out):
        a1.add_patch(Circle((res.x + 1, res.y + 1), r, fill=False, color="cyan",
                            ls="--", lw=0.8))
    for s in res.field:
        a1.plot(s.x + 1, s.y + 1, "x", color="orange", ms=6)
    title = f"{name}: m1 = {res.m1:.2f} (red)" if res.m1 is not None else name
    a1.set_title(title + "\nyellow: growth-curve radii · cyan: sky · ×: stars taken out",
                 fontsize=9)

    step = max(1, max(img.shape) // 1200)
    small = stretch(img[::step, ::step])
    a2.imshow(small, origin="lower", cmap="gray",
              extent=(.5, img.shape[1] + .5, .5, img.shape[0] + .5),
              vmin=np.percentile(small, 5), vmax=np.percentile(small, 99.5))
    a2.add_patch(Circle((res.x + 1, res.y + 1), r_out, fill=False, color="cyan", lw=1))
    for c in res.comps:
        if not math.isfinite(c.x):
            continue
        ok = not c.status
        a2.add_patch(Circle((c.x + 1, c.y + 1), 25, fill=False,
                            color="lime" if ok else "red", lw=1))
        a2.annotate(f"{c.vmag:.1f}" + ("" if ok else "✗"), (c.x + 1, c.y + 1),
                    xytext=(6, 6), textcoords="offset points", fontsize=7,
                    color="lime" if ok else "red")
    a2.set_title("comparison stars (green: used, red ✗: not used) — "
                 "image as stored (FITS y up)", fontsize=9)
    for a in (a1, a2):
        a.set_xlabel("x (FITS)")
        a.set_ylabel("y (FITS)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Siril (Scripts menu / pyscript)
# ─────────────────────────────────────────────────────────────────────────────

def parse_header_text(text: str) -> dict:
    """Header cards as Siril hands them over (one per line) → dict."""
    hdr: dict = {}
    lines = text.splitlines()
    if len(lines) <= 1 and len(text) > 80:       # one unbroken 80-column block
        lines = [text[i:i + 80] for i in range(0, len(text), 80)]
    for line in lines:
        key = line[:8].strip()
        if key and line[8:10] == "= " and key not in hdr:
            hdr[key] = _card_value(line[10:])
    return hdr


def siril_scale(data: np.ndarray) -> np.ndarray:
    """Siril's pixel data as float ADU: Siril keeps 32-bit float images
    normalised, 1.0 = the top of the 16-bit range (values above 1 are
    possible, e.g. after a stack)."""
    out = np.asarray(data, dtype=np.float64)
    if np.issubdtype(np.asarray(data).dtype, np.floating):
        out = out * FLOAT_SCALE
    return out


def _circle(cx: float, cy: float, r: float, n: int = 72) -> list[tuple[float, float]]:
    return [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n))
            for k in range(n)]


def overlay_result(siril, res: CometResult) -> None:
    """Draw the chosen aperture, the sky annulus and the comparison stars on
    the image in Siril (cleared by Siril's overlay button)."""
    from sirilpy.models import FPoint, Polygon
    h = res.img.shape[0]

    def add(x, y, r, color, legend=None):
        cx, cy = np_to_siril(x, y, h)
        siril.overlay_add_polygon(Polygon(points=[FPoint(px, py) for px, py in _circle(cx, cy, r)],
                                          color=color, fill=False, legend=legend))
    siril.overlay_clear_polygons()
    if res.best is not None:
        g = res.growth[res.best]
        add(res.x, res.y, g.radius_px, 0xFF3030FF,
            f"m1 {res.m1:.2f}" if res.m1 is not None else None)
    for r in res.sky[2:]:
        add(res.x, res.y, r, 0x30E0E0C0)
    for c in res.comps:
        if math.isfinite(c.x):
            add(c.x, c.y, max(8.0, 3 * res.fwhm), 0x30FF30FF if not c.status else 0xFF8080A0,
                f"{c.vmag:.1f}" if not c.status else None)


def ask_settings(siril, info: str, has_sel: bool, defaults: dict) -> Optional[dict]:
    """A small window for the comet's name and rough magnitude; None if
    cancelled."""
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    root.title("Comet m1 photometry")
    try:
        from sirilpy import tksiril
        tksiril.match_theme_to_siril(root, siril)
    except Exception:  # noqa: BLE001 — the plain theme works too
        pass
    frm = ttk.Frame(root, padding=12)
    frm.grid(sticky="nsew")
    ttk.Label(frm, text=info, justify="left").grid(row=0, column=0, columnspan=2,
                                                    sticky="w", pady=(0, 10))
    fields = {}
    rows = [("name", "Comet designation (JPL Horizons)"
             + (" — optional" if has_sel else ""), defaults.get("name") or ""),
            ("mag", "Rough comet magnitude", f"{defaults.get('mag', 11.0):g}"),
            ("radii", "Aperture radii, arcsec (blank = default)", ""),
            ("sky", "Sky annulus, arcmin: inner outer (blank = auto)",
             " ".join(f"{v:g}" for v in defaults.get("sky") or []))]
    for i, (key, label, val) in enumerate(rows, start=1):
        ttk.Label(frm, text=label).grid(row=i, column=0, sticky="w", padx=(0, 8), pady=2)
        e = ttk.Entry(frm, width=24)
        e.insert(0, val)
        e.grid(row=i, column=1, sticky="ew", pady=2)
        fields[key] = e
    result: dict = {}
    err = ttk.Label(frm, text="", foreground="red")
    err.grid(row=len(rows) + 1, column=0, columnspan=2, sticky="w")

    def run():
        name = fields["name"].get().strip()
        try:
            mag = float(fields["mag"].get())
            radii = [float(v) for v in fields["radii"].get().replace(",", " ").split()]
            sky = [float(v) for v in fields["sky"].get().replace(",", " ").split()]
        except ValueError:
            err.config(text="Magnitude, radii and sky annulus must be numbers")
            return
        if sky and (len(sky) != 2 or sky[0] >= sky[1]):
            err.config(text="Sky annulus: two numbers, inner then outer (arcmin)")
            return
        if not name and not has_sel:
            err.config(text="Enter the designation, or close this window, draw a "
                            "selection around the comet and run the script again")
            return
        result.update(name=name or None, mag=mag, radii=radii or None,
                      sky=tuple(sky) if sky else None)
        root.destroy()

    btn = ttk.Frame(frm)
    btn.grid(row=len(rows) + 2, column=0, columnspan=2, sticky="e", pady=(10, 0))
    ttk.Button(btn, text="Cancel", command=root.destroy).pack(side="right", padx=(6, 0))
    ttk.Button(btn, text="Measure", command=run).pack(side="right")
    root.bind("<Return>", lambda _e: run())
    fields["name"].focus_set()
    root.mainloop()
    return result or None


def siril_main(a) -> int:
    """Measure the image loaded in Siril. The comet is the selection drawn
    around it, else it is found by its designation (JPL Horizons)."""
    try:
        import sirilpy
    except ImportError:
        print("No image given. Run this script from Siril (Scripts menu), or "
              "give a FITS file: python comet_phot.py IMAGE --name …", file=sys.stderr)
        return 2
    siril = sirilpy.SirilInterface()
    siril.connect()

    def log(msg: str) -> None:
        for line in str(msg).splitlines() or [" "]:
            siril.log(line or " ")     # Siril refuses an empty message

    def fail(msg: str) -> int:
        log(f"Comet photometry: {msg}")
        try:
            siril.error_messagebox(msg)
        except Exception:  # noqa: BLE001 — no GUI (siril-cli)
            pass
        return 1

    if not siril.is_image_loaded():
        return fail("Load the comet image in Siril first (a single image, not a sequence).")
    filename = siril.get_image_filename() or "siril_image"
    hdr = parse_header_text(siril.get_image_fits_header() or "")
    data = siril_scale(siril.get_image_pixeldata())
    img, hdr, channel = green_of(data, hdr)
    wcs = has_wcs(hdr)

    sel = None
    try:
        s = siril.get_siril_selection()
        if s and s[2] > 0 and s[3] > 0:
            sel = s
    except Exception:  # noqa: BLE001
        sel = None
    xy_siril = (sel[0] + sel[2] / 2 - 0.5, sel[1] + sel[3] / 2 - 0.5) if sel else None

    settings = {"name": a.name, "mag": a.mag_guess,
                "radii": a.radii_arcsec,
                "sky": tuple(a.sky_arcmin) if a.sky_arcmin else None}
    if not (a.name or a.radec or a.xy or a.no_dialog):
        info = (f"Image: {Path(filename).name}\n"
                f"Plate solved: {'yes' if wcs else 'NO — comparison stars need a WCS'}\n"
                + (f"Comet: the selection at {xy_siril[0]:.0f}, {xy_siril[1]:.0f}"
                   if sel else "Comet: no selection — found by its designation"))
        try:
            got = ask_settings(siril, info, sel is not None, settings)
        except Exception as e:  # noqa: BLE001 — no display (siril-cli)
            return fail(f"cannot open the settings window ({e}); pass --name, "
                        "or draw a selection, as script arguments")
        if got is None:
            log("Comet photometry: cancelled")
            return 0
        settings = got
    if not wcs:
        log("Comet photometry: the image has no WCS — only instrumental magnitudes. "
            "Plate solve it (Tools → Astrometry → Image Plate Solver) for m1.")

    name = settings["name"] or Path(filename).stem
    try:
        res = measure_green(
            img, hdr, channel, filename,
            designation=None if (a.xy or a.radec or sel) else settings["name"],
            radec=tuple(a.radec) if a.radec else None,
            xy_siril=tuple(a.xy) if a.xy else (None if a.radec else xy_siril),
            radii_px=a.radii, radii_arcsec=settings["radii"],
            sky_arcmin=settings["sky"],
            mag_guess=settings["mag"], saturation=a.saturation, on_log=log)
    except Exception as e:  # noqa: BLE001 — report it in Siril
        return fail(str(e))
    out = a.out or Path(siril.get_siril_wd() or Path(filename).parent) / \
        f"comet_{Path(filename).stem}"
    files = write_outputs(res, out, name, on_log=log)
    log("")
    log(summary(res, name))
    log(f"Written to {out}: " + ", ".join(f.name for f in files))
    try:
        overlay_result(siril, res)
    except Exception as e:  # noqa: BLE001 — no GUI, or an older Siril
        log(f"(no overlay: {e})")
    if res.m1 is not None:
        g = res.growth[res.best]
        msg = (f"{name}\nm1 = {res.m1:.2f} ± {res.m1_err:.2f} "
               f"[{'G (≈V)' if res.zp is not None else 'instrumental'}]\n"
               f"aperture radius {g.radius_px:.0f} px"
               + (f" ({g.radius_arcsec / 60:.2f}′)" if g.radius_arcsec else "")
               + (f"\n\n" + "\n".join(res.notes) if res.notes else "")
               + f"\n\nDetails and aperture picture:\n{out}")
        try:
            siril.info_messagebox(msg)
        except Exception:  # noqa: BLE001
            pass
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Comet total magnitude (m1) on a plate-solved Seestar image.")
    ap.add_argument("image", type=Path, nargs="?",
                    help="stacked FITS (RGB, Bayer or green only); leave out when "
                         "run from Siril: the image loaded in Siril is used")
    ap.add_argument("--name", help="comet designation for JPL Horizons, e.g. 'C/2025 A6'")
    ap.add_argument("--radec", nargs=2, type=float, metavar=("RA", "DEC"),
                    help="comet position, degrees")
    ap.add_argument("--xy", nargs=2, type=float, metavar=("X", "Y"),
                    help="comet pixel as Siril's status bar shows it (y down)")
    ap.add_argument("--radii", type=float, nargs="+",
                    help="aperture radii in px (default: 20″…300″)")
    ap.add_argument("--radii-arcsec", type=float, nargs="+",
                    help="aperture radii in arcsec")
    ap.add_argument("--sky-arcmin", type=float, nargs=2, metavar=("INNER", "OUTER"),
                    help="sky annulus radii in arcmin (default: just outside the "
                         "largest aperture); radii inside it are dropped")
    ap.add_argument("--mag-guess", type=float, default=11.0,
                    help=f"rough comet magnitude: comparison stars are taken "
                         f"±{COMP_DVMAG:g} mag around it (default 11)")
    ap.add_argument("--saturation", type=float,
                    help="pixel value taken as clipped (default: found from the image)")
    ap.add_argument("--out", type=Path, help="output folder (default: next to the image)")
    ap.add_argument("--no-dialog", action="store_true",
                    help="from Siril: no settings window (the selection marks the comet)")
    a = ap.parse_args(argv)
    if a.image is None:
        return siril_main(a)
    if not (a.name or a.radec or a.xy):
        ap.error("give --name, --radec or --xy")
    name = a.name or a.image.stem
    try:
        res = measure_comet(a.image, designation=a.name,
                            radec=tuple(a.radec) if a.radec else None,
                            xy_siril=tuple(a.xy) if a.xy else None,
                            radii_px=a.radii, radii_arcsec=a.radii_arcsec,
                            sky_arcmin=tuple(a.sky_arcmin) if a.sky_arcmin else None,
                            mag_guess=a.mag_guess, saturation=a.saturation)
    except Exception as e:  # noqa: BLE001 — a CLI: report and stop
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    out = a.out or a.image.parent / f"comet_{a.image.stem}"
    files = write_outputs(res, out, name)
    print()
    print(summary(res, name), end="")
    print(f"\nWritten to {out}: " + ", ".join(f.name for f in files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
