"""Comet m1 photometry on a synthetic plate-solved image."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import comet_phot as comet  # noqa: E402

SHAPE = (500, 600)            # rows, cols
SCALE = 2.4                   # arcsec / px
SKY = 500.0
ZP = 25.0                     # V = ZP − 2.5 log10(flux)
FWHM = 3.0
COMET_XY = (300.0, 250.0)     # numpy
COMET_SIGMA = 14.0            # px, Gaussian coma
COMET_V = 11.0
CLIP = 60000.0
WCS = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
       "CRVAL1": 80.0, "CRVAL2": -10.0, "CRPIX1": 300.5, "CRPIX2": 250.5,
       "CD1_1": -SCALE / 3600, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": SCALE / 3600}

# comparison stars: numpy (x, y), V
COMPS = [(80, 80, 10.5), (520, 90, 11.2), (90, 420, 11.8), (500, 410, 10.9),
         (150, 250, 12.0), (450, 250, 11.5), (300, 60, 10.2), (300, 440, 11.0)]
BRIGHT = (60, 300, 6.0)       # clipped
FIELD_STAR = (300 + 25.0, 250 - 20.0, 12.5)   # inside the coma


def _flux(v):
    return 10 ** (-0.4 * (v - ZP))


def _render(seed=3, comet_trail=0.0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]].astype(float)
    img = np.full(SHAPE, SKY)
    s = FWHM / 2.3548
    for x, y, v in COMPS + [BRIGHT, FIELD_STAR]:
        img += _flux(v) / (2 * math.pi * s * s) * np.exp(
            -((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    # coma: a Gaussian, optionally smeared along x (a trailed comet)
    n = 9 if comet_trail else 1
    for k in range(n):
        dx = (k / (n - 1) - 0.5) * comet_trail if n > 1 else 0.0
        img += _flux(COMET_V) / n / (2 * math.pi * COMET_SIGMA ** 2) * np.exp(
            -((xx - COMET_XY[0] - dx) ** 2 + (yy - COMET_XY[1]) ** 2)
            / (2 * COMET_SIGMA ** 2))
    img = np.minimum(img + rng.normal(0, 4.0, SHAPE), CLIP)
    return img


def _write_fits(path, planes, extra=None):
    """planes: one 2-D array, or a list of them (NAXIS3)."""
    if isinstance(planes, np.ndarray):
        planes = [planes]
    ny, nx = planes[0].shape
    cards = ["SIMPLE  =                    T", "BITPIX  =                  -32",
             f"NAXIS   = {3 if len(planes) > 1 else 2:>20}",
             f"NAXIS1  = {nx:>20}", f"NAXIS2  = {ny:>20}"]
    if len(planes) > 1:
        cards.append(f"NAXIS3  = {len(planes):>20}")
    hdr = {"DATE-OBS": "2026-12-18T20:00:00", "EXPTIME": 600.0, **WCS, **(extra or {})}
    for k, v in hdr.items():
        val = f"'{v}'" if isinstance(v, str) else f"{v:>20}"
        cards.append(f"{k:<8}= {val}")
    cards.append("END")
    head = "".join(c.ljust(80)[:80] for c in cards).encode("ascii")
    head += b" " * (-len(head) % 2880)
    data = b"".join((p.astype(">f4")).tobytes() for p in planes)
    data += b"\0" * (-len(data) % 2880)
    path.write_bytes(head + data)
    return path


def _cat():
    rows = []
    for x, y, v in COMPS + [BRIGHT]:
        ra, dec = comet.pixel_to_sky(x + 1, y + 1, WCS)
        rows.append({"ra": ra, "dec": dec, "vmag": v, "name": f"C{v:.1f}"})
    return rows


RADII = [8, 15, 22, 30, 40, 50, 60, 70]


def _measure(path, **kw):
    kw.setdefault("radii_px", RADII)
    kw.setdefault("comps", _cat())
    return comet.measure_comet(path, on_log=None, **kw)


def test_m1_recovered(tmp_path):
    p = _write_fits(tmp_path / "c.fit", _render())
    ra, dec = comet.pixel_to_sky(COMET_XY[0] + 1, COMET_XY[1] + 1, WCS)
    res = _measure(p, radec=(ra, dec))
    assert res.levelled
    assert res.m1 == pytest.approx(COMET_V, abs=0.05)
    assert res.zp == pytest.approx(ZP, abs=0.03)
    assert res.growth[res.best].radius_px >= 40     # ≈ 3σ of the coma
    assert (res.x, res.y) == pytest.approx(COMET_XY, abs=1.0)


def test_field_star_in_coma_is_taken_out(tmp_path):
    p = _write_fits(tmp_path / "c.fit", _render())
    res = _measure(p, xy_np=COMET_XY)
    g = res.growth[res.best]
    assert g.n_stars == 1
    assert g.stars_flux == pytest.approx(_flux(FIELD_STAR[2]), rel=0.15)
    # small apertures do not hold it
    assert res.growth[0].n_stars == 0


def test_clipped_comp_is_not_used(tmp_path):
    p = _write_fits(tmp_path / "c.fit", _render())
    res = _measure(p, xy_np=COMET_XY)
    bright = [c for c in res.comps if c.vmag == BRIGHT[2]][0]
    assert bright.status.startswith("clipped")
    assert res.saturation < CLIP


def test_trailed_comet_still_levels_off(tmp_path):
    p = _write_fits(tmp_path / "c.fit", _render(comet_trail=30.0))
    res = _measure(p, xy_np=COMET_XY)
    assert res.m1 == pytest.approx(COMET_V, abs=0.06)


def test_too_small_radii_do_not_level_off(tmp_path):
    p = _write_fits(tmp_path / "c.fit", _render())
    res = _measure(p, xy_np=COMET_XY, radii_px=[4, 6, 8, 10])
    assert not res.levelled
    assert any("NOT LEVELLED" in n and "still brightens" in n for n in res.notes)


def test_green_plane_of_rgb(tmp_path):
    g = _render()
    p = _write_fits(tmp_path / "rgb.fit", [g * 0.3, g, g * 2.0])
    img, hdr, how = comet.load_green(p)
    assert "RGB" in how
    assert img.mean() == pytest.approx(g.mean(), rel=1e-4)
    res = _measure(p, xy_np=COMET_XY)
    assert res.m1 == pytest.approx(COMET_V, abs=0.05)


def test_bayer_image_is_binned_with_its_wcs(tmp_path):
    raw = np.zeros((40, 60))
    raw[0::2, 0::2] = 100     # G of GRBG
    raw[1::2, 1::2] = 300     # G
    raw[0::2, 1::2] = 7       # R
    raw[1::2, 0::2] = 9       # B
    p = _write_fits(tmp_path / "cfa.fit", raw, {"BAYERPAT": "GRBG"})
    img, hdr, how = comet.load_green(p)
    assert img.shape == (20, 30)
    assert np.allclose(img, 200)
    # binned FITS pixel 1 covers raw FITS pixels 1–2: its centre is raw 1.5
    ra, dec = comet.pixel_to_sky(1, 1, hdr)
    ra0, dec0 = comet.pixel_to_sky(1.5, 1.5, WCS)
    assert (ra, dec) == pytest.approx((ra0, dec0), abs=1e-7)


def test_plateau_index():
    # three radii in a row within 0.03: the middle one
    assert comet.plateau_index([12.0, 11.4, 11.1, 11.03, 11.01, 11.0]) == (4, True)
    # only the last two agree
    assert comet.plateau_index([12.0, 11.4, 11.1, 11.045, 11.01, 11.0]) == (5, True)
    assert comet.plateau_index([12.0, 11.5, 11.0]) == (2, False)
    assert comet.plateau_index([None, 11.0, 11.01]) == (2, True)
    assert comet.plateau_index([None, None]) == (None, False)


def test_plateau_before_the_curve_goes_astray():
    # C/2024 T5, Seestar S50 2026-12-17: flat at 1.5′–2.5′, then a clipped
    # star (3′) and a sky gradient with dozens of field stars (4′–5′)
    mags = [12.990, 12.689, 12.507, 12.429, 12.289, 12.288, 12.294, 11.828, 12.450, 12.522]
    assert comet.plateau_index(mags) == (5, True)
    assert comet.plateau_spread(mags, 5) == pytest.approx(0.006)


@pytest.mark.parametrize("given, command", [
    ("12P/Pons-Brooks", "DES=12P;CAP;NOFRAG"),
    ("12p", "DES=12P;CAP;NOFRAG"),
    ("C/2025 A6 (Lemmon)", "DES=C/2025 A6;CAP;NOFRAG"),
    ("DES=1000123;", "DES=1000123;"),
])
def test_horizons_command(given, command):
    assert comet.horizons_command(given) == command


def test_parse_horizons():
    text = (" Date__(UT)__HR:MN:SC.fff, , , R.A._(ICRF), DEC_(ICRF),\n"
            "$$SOE\n 2026-Dec-19 00:00:00.000,*, ,   252.01344,  -30.98166,\n$$EOE\n")
    assert comet.parse_horizons(text) == (252.01344, -30.98166)
    with pytest.raises(ValueError, match="no ephemeris"):
        comet.parse_horizons("Multiple major-bodies match string\n  12P ...")


def test_header_site():
    assert comet.header_site({"SITELONG": 139.5, "SITELAT": 35.25}) == (139.5, 35.25, 0.0)
    lon, lat, alt = comet.header_site({"SITELONG": "-70 30 00", "SITELAT": "-30 15 00",
                                       "SITEELEV": 2200})
    assert (lon, lat, alt) == pytest.approx((-70.5, -30.25, 2.2))
    assert comet.header_site({}) is None


def test_horizons_used_for_position(tmp_path, monkeypatch):
    p = _write_fits(tmp_path / "c.fit", _render())
    ra, dec = comet.pixel_to_sky(COMET_XY[0] + 1 + 4, COMET_XY[1] + 1 - 3, WCS)
    seen = {}

    def fake(des, jd, site=None):
        seen.update(des=des, jd=jd)
        return ra, dec
    monkeypatch.setattr(comet, "horizons_radec", fake)
    res = _measure(p, designation="C/2099 Z1")
    assert seen["des"] == "C/2099 Z1"
    assert seen["jd"] == pytest.approx(comet.dateobs_to_jd("2026-12-18T20:05:00"))
    assert (res.x, res.y) == pytest.approx(COMET_XY, abs=1.0)   # re-centred


def test_outputs(tmp_path):
    p = _write_fits(tmp_path / "c.fit", _render())
    res = _measure(p, xy_np=COMET_XY)
    files = comet.write_outputs(res, tmp_path / "out", "test", on_log=None)
    names = {f.name for f in files}
    assert {"comet_growth.csv", "comet_comps.csv", "comet_result.txt"} <= names
    text = (tmp_path / "out" / "comet_result.txt").read_text(encoding="utf-8")
    assert "m1 = 11.0" in text and "← m1" in text


def test_cli_needs_a_position(tmp_path):
    p = _write_fits(tmp_path / "c.fit", _render())
    with pytest.raises(SystemExit):
        comet.main([str(p)])


# ── self-contained helpers ──────────────────────────────────────────────────

@pytest.mark.parametrize("px, py", [(1, 1), (300.5, 250.5), (600, 1), (17.3, 480.9)])
def test_pixel_to_sky_inverts_sky_to_pixel(px, py):
    ra, dec = comet.pixel_to_sky(px, py, WCS)
    assert comet.sky_to_pixel(ra, dec, WCS) == pytest.approx((px, py), abs=1e-6)


def test_wcs_from_cdelt():
    hdr = {"CRVAL1": 10.0, "CRVAL2": 20.0, "CRPIX1": 5, "CRPIX2": 5,
           "CDELT1": -0.001, "CDELT2": 0.001}
    assert comet.pixel_to_sky(5, 5, hdr) == pytest.approx((10.0, 20.0))
    assert comet.sky_to_pixel(10.0, 20.0, {}) == (None, None)


def test_reads_16bit_with_bzero(tmp_path):
    img = np.array([[0, 1000], [40000, 65535]], dtype=float)
    cards = ["SIMPLE  =                    T", "BITPIX  =                   16",
             "NAXIS   =                    2", "NAXIS1  =                    2",
             "NAXIS2  =                    2", "BZERO   =                32768",
             "OBJECT  = 'it''s'", "END"]
    head = "".join(c.ljust(80) for c in cards).encode()
    head += b" " * (-len(head) % 2880)
    data = (img - 32768).astype(">i2").tobytes()
    (tmp_path / "i.fit").write_bytes(head + data + b"\0" * (-len(data) % 2880))
    out, hdr = comet.read_fits_image(tmp_path / "i.fit")
    assert np.array_equal(out, img)
    assert hdr["OBJECT"] == "it's"


def test_normalised_float_is_scaled(tmp_path):
    p = _write_fits(tmp_path / "f.fit", np.full((10, 12), 0.5))
    img, _ = comet.read_fits_image(p)
    assert img[0, 0] == pytest.approx(0.5 * comet.FLOAT_SCALE)


def test_dateobs_to_jd():
    assert comet.dateobs_to_jd("2000-01-01T12:00:00") == 2451545.0
    assert comet.dateobs_to_jd("2026-12-18T20:00:00.500") == pytest.approx(
        2461393.3333391, abs=1e-6)
    assert comet.dateobs_to_jd("yesterday") is None


class _Resp:
    def __init__(self, text="", data=None, status=200):
        self.text, self._data, self.status_code = text, data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self._data


APASS_TSV = ("#\n\nRAJ2000\tDEJ2000\tVmag\te_Vmag\ndeg\tdeg\tmag\tmag\n"
             "----------\t----------\t------\t------\n"
             "079.993302\t-10.012566\t12.266\t 0.026\n"
             "079.949351\t-10.000164\t10.721\t 0.028\n"
             "080.066073\t-10.040837\t11.044\t 0.037\n")


def test_apass_tries_the_next_mirror(monkeypatch):
    import requests
    asked = []

    def get(url, params, timeout):
        asked.append(url)
        if "unistra" in url:
            return _Resp("<html>Page unavailable</html>")
        return _Resp(APASS_TSV)
    monkeypatch.setattr(requests, "get", get)
    rows, src = comet.fetch_comps(80.0, -10.0, 11.0, radius_deg=0.3, n=2, dvmag=3)
    assert src == "APASS DR9"
    assert [r["vmag"] for r in rows] == [11.044, 10.721]     # closest to 11 first
    assert "unistra" in asked[0] and "cfa" in asked[1]


def test_vsp_when_vizier_is_down(monkeypatch):
    import requests

    def get(url, params, timeout):
        if "vizier" in url:
            raise requests.ConnectionError("down")
        return _Resp(data={"photometry": [
            {"auid": "000-AAA-111", "ra": "05:20:00.00", "dec": "-10:00:00.0",
             "bands": [{"band": "V", "mag": 11.5, "error": 0.02}]},
            {"auid": "000-AAA-222", "ra": "05:20:10.00", "dec": "-10:05:00.0",
             "bands": [{"band": "B", "mag": 12.0, "error": 0.02}]},     # no V
            {"auid": "000-AAA-333", "ra": "06:20:00.00", "dec": "-10:00:00.0",
             "bands": [{"band": "V", "mag": 11.0, "error": 0.02}]},     # far
        ]})
    monkeypatch.setattr(requests, "get", get)
    rows, src = comet.fetch_comps(80.0, -10.0, 11.0, radius_deg=0.3, n=5, dvmag=3)
    assert src == "AAVSO VSP"
    assert [r["name"] for r in rows] == ["000-AAA-111"]


# ── Siril conventions (checked on Siril 1.4.5 with siril-cli) ───────────────

def test_siril_pixels_count_from_the_top():
    # Siril's region [5, 485, 10, 10] of a 500-row image holds FITS row 5
    assert comet.siril_to_np(10, 490, 500) == (10, 9)
    x, y = comet.np_to_siril(10, 9, 500)
    assert (x, y) == (10.5, 490.5)


def test_cli_xy_is_read_as_siril_shows_it(tmp_path):
    p = _write_fits(tmp_path / "c.fit", _render())
    sx, sy = COMET_XY[0], SHAPE[0] - 1 - COMET_XY[1] + 7   # a little off
    res = _measure(p, xy_siril=(sx + 5, sy))
    assert (res.x, res.y) == pytest.approx(COMET_XY, abs=1.0)


def test_parse_header_text():
    text = ("SIMPLE  =                    T / file does conform\n"
            "CRVAL1  =                  80. / [deg] Axis1 reference value\n"
            "OBJECT  = 'C/2025 A6'          / name\n"
            "HISTORY plate solved\nEND")
    hdr = comet.parse_header_text(text)
    assert hdr == {"SIMPLE": True, "CRVAL1": 80.0, "OBJECT": "C/2025 A6"}
    block = "".join(c.ljust(80) for c in text.splitlines())
    assert comet.parse_header_text(block) == hdr


def test_siril_scale():
    f = np.array([[0.0, 0.5], [1.0, 0.25]], dtype=np.float32)
    assert comet.siril_scale(f)[0, 1] == pytest.approx(0.5 * comet.FLOAT_SCALE)
    assert comet.siril_scale(f * 2)[1, 0] == pytest.approx(2 * comet.FLOAT_SCALE)
    u = np.array([[0, 40000]], dtype=np.uint16)
    assert comet.siril_scale(u)[0, 1] == 40000


def test_green_of_siril_planes():
    d = np.stack([np.full((4, 6), v) for v in (1.0, 2.0, 3.0)])
    img, _hdr, how = comet.green_of(d, {})
    assert np.all(img == 2.0) and "RGB" in how
    img, _hdr, how = comet.green_of(d[:1], {})
    assert img.shape == (4, 6) and "mono" in how


def test_radii_reaching_a_clipped_star_are_not_used(tmp_path):
    img = _render()
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]].astype(float)
    sx, sy = COMET_XY[0] - 62, COMET_XY[1] + 10          # between radii 60 and 70
    img = np.minimum(img + 4e6 / (2 * math.pi * 1.3 ** 2) * np.exp(
        -((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * 1.3 ** 2)), CLIP)
    p = _write_fits(tmp_path / "c.fit", img)
    res = _measure(p, xy_np=COMET_XY)
    assert [g.n_clipped > 0 for g in res.growth] == [r >= 60 for r in RADII]
    assert res.growth[res.best].n_clipped == 0
    assert res.m1 == pytest.approx(COMET_V, abs=0.05)
    assert any("clipped star" in n for n in res.notes)


def test_field_star_apcorr():
    img = _render()
    stars = comet.detect_stars(img)
    # Gaussian stars: 1.5 FWHM already holds 99.8 % of the light
    k = comet.field_star_apcorr(img, stars, FWHM, CLIP * 0.98, (*COMET_XY, 130))
    assert 1.0 <= k < 1.02
    # stars with wide wings: a second, wider Gaussian holding 10 % of the flux
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]].astype(float)
    for x, y, v in COMPS:
        img = img + 0.1 * _flux(v) / (2 * math.pi * 3.0 ** 2) * np.exp(
            -((xx - x) ** 2 + (yy - y) ** 2) / (2 * 3.0 ** 2))
    k = comet.field_star_apcorr(img, comet.detect_stars(img), FWHM, CLIP * 0.98,
                                (*COMET_XY, 130))
    assert k > 1.02


def test_sky_level_is_not_rounded_to_whole_adu():
    rng = np.random.default_rng(7)
    sky = np.round(rng.normal(830.5, 4.4, 50000))      # integers, as a Seestar stack
    level, sig, n = comet._clipped_sky(sky)
    assert level == pytest.approx(830.5, abs=0.05)
    assert sig == pytest.approx(4.4, rel=0.1)


def _bowl(img, depth):
    """Sky brighter away from the comet: a Seestar stack's vignetting
    correction left a shallow bowl (29P, 2026-12-18: ≈0.5 ADU)."""
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]].astype(float)
    r = np.hypot(xx - COMET_XY[0], yy - COMET_XY[1])
    return img + depth * np.minimum(1.0, (r / 240) ** 2)


def test_coma_edge_found_in_the_radial_profile():
    img = _bowl(_render(), 3.0)
    cands, prof = comet.coma_edge(img, *COMET_XY, FWHM, 240, 8)
    r_edge = cands[0]
    # the Gaussian coma (σ 14 px) has faded below the noise by ≈ 3.5–4.5 σ
    assert 40 <= r_edge <= 75
    assert prof[0][1] > prof[-1][1] - 3.0     # the profile falls first


def test_automatic_annulus_beats_a_bowl(tmp_path):
    p = _write_fits(tmp_path / "c.fit", _bowl(_render(), 3.0))
    res = comet.measure_comet(p, xy_np=COMET_XY, comps=_cat(), on_log=None)
    assert res.levelled
    assert res.m1 == pytest.approx(COMET_V, abs=0.08)
    # an annulus outside a large aperture (125 px) sits on the rim of the
    # bowl: the sky is over-subtracted and the curve turns fainter
    far = comet.measure_comet(p, xy_np=COMET_XY, comps=_cat(), on_log=None,
                              radii_px=[20, 30, 40, 50, 60, 80, 100, 125])
    assert far.growth[-1].mag > COMET_V + 0.1


def test_distinct_radii():
    assert comet._distinct([100, 118.9, 118.9, 119.5, 136, 30]) == [30, 100, 118.9, 136]


def test_mid_exposure_seestar_stack_ends_at_date_obs():
    end = comet.dateobs_to_jd("2026-12-19T09:29:36")
    jd, how = comet.mid_exposure({"DATE-OBS": "2026-12-19T09:29:36", "EXPTIME": 30.0,
                                  "STACKCNT": 80, "TOTALEXP": 2400.0})
    assert jd == pytest.approx(end - 1200 / 86400, abs=1e-7)
    assert "Seestar" in how


def test_mid_exposure_single_frame_starts_at_date_obs():
    start = comet.dateobs_to_jd("2026-12-19T09:00:00")
    jd, how = comet.mid_exposure({"DATE-OBS": "2026-12-19T09:00:00", "EXPTIME": 30.0})
    assert jd == pytest.approx(start + 15 / 86400, abs=1e-7)
    assert comet.mid_exposure({})[0] is None


@pytest.mark.parametrize("start", [-40, 40])
def test_trailed_comet_centred_on_the_middle_of_its_trail(start):
    img = _render(comet_trail=80.0)
    x, y = comet.centre_on_light(img, COMET_XY[0] + start, COMET_XY[1], FWHM)
    assert math.hypot(x - COMET_XY[0], y - COMET_XY[1]) < 3


def test_round_comet_centre_on_light_stays_put():
    img = _render()
    x, y = comet.centre_on_light(img, COMET_XY[0] + 0.3, COMET_XY[1] - 0.2, FWHM)
    assert math.hypot(x - COMET_XY[0], y - COMET_XY[1]) < 1


def test_trailed_comet_measured_from_one_end(tmp_path):
    p = _write_fits(tmp_path / "c.fit", _render(comet_trail=80.0))
    ra, dec = comet.pixel_to_sky(COMET_XY[0] + 41, COMET_XY[1] + 1, WCS)
    res = _measure(p, radec=(ra, dec))
    assert abs(res.x - COMET_XY[0]) < 3
    assert res.m1 == pytest.approx(COMET_V, abs=0.05)


def test_star_on_the_aperture_edge_taken_out_by_its_share(tmp_path):
    img = _render()
    s = FWHM / 2.3548
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]].astype(float)
    sx, sy = COMET_XY[0] - 28.28, COMET_XY[1] + 28.28     # on the 40 px aperture edge
    img += _flux(10.5) / (2 * math.pi * s * s) * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * s * s))
    p = _write_fits(tmp_path / "c.fit", img)
    ra, dec = comet.pixel_to_sky(COMET_XY[0] + 1, COMET_XY[1] + 1, WCS)
    res = _measure(p, radec=(ra, dec))
    mags = {round(g.radius_px): g.mag for g in res.growth}
    assert abs(mags[40] - mags[30]) < 0.15 and abs(mags[50] - mags[40]) < 0.15
    assert comet._edge_share(0, 3) == pytest.approx(0.5)
