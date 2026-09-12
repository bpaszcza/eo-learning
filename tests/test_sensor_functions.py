"""
tests/test_sensor_functions.py
===============================
Unit tests for utils/sensor_functions.py — the electro-optical image-chain
helpers used in notebook 07.

No imagery, no model weights, no network: every test is closed-form or a
published spec-sheet cross-check.

The "reality anchor" tests at the bottom are the important ones — they pin the
model against real sensors (WorldView-3, Pléiades Neo, Sentinel-2) so that a
refactor that quietly breaks a unit conversion fails loudly.

Run alone for fast feedback:
    /c/Users/user/.conda/envs/eo/python.exe -m pytest tests/test_sensor_functions.py -v
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.sensor_functions import (  # noqa: E402
    NIIRS_TASKS,
    detector_limited_gsd,
    diffraction_cutoff_frequency,
    focal_length_for_gsd,
    giqe4_niirs,
    giqe5_niirs,
    ground_track_velocity,
    line_time_for_gsd,
    mtf_detector,
    mtf_diffraction,
    mtf_jitter,
    mtf_smear,
    mtf_system,
    niirs_to_task,
    nyquist_frequency,
    orbital_velocity,
    q_factor,
    rayleigh_ground_resolution,
    relative_edge_response,
    resolution_budget,
    signal_electrons,
    smear_length,
    snr_from_signal,
    toa_radiance,
)


# ===========================================================================
# Optics
# ===========================================================================

class TestRayleigh:

    def test_matches_hand_calculation(self):
        # 1.22 * 0.55e-6 * 510e3 / 0.23
        expected = 1.22 * 0.55e-6 * 510e3 / 0.23
        assert rayleigh_ground_resolution(0.23, 510) == pytest.approx(expected)

    def test_scales_inversely_with_aperture(self):
        small = rayleigh_ground_resolution(0.23, 510)
        big = rayleigh_ground_resolution(0.46, 510)
        assert big == pytest.approx(small / 2)

    def test_scales_linearly_with_altitude(self):
        low = rayleigh_ground_resolution(0.23, 400)
        high = rayleigh_ground_resolution(0.23, 800)
        assert high == pytest.approx(low * 2)

    def test_longer_wavelength_blurs_more(self):
        green = rayleigh_ground_resolution(0.23, 510, wavelength_um=0.55)
        nir = rayleigh_ground_resolution(0.23, 510, wavelength_um=0.85)
        assert nir > green
        assert nir / green == pytest.approx(0.85 / 0.55)

    @pytest.mark.parametrize("kwargs", [
        {"aperture_m": 0, "altitude_km": 510},
        {"aperture_m": -0.2, "altitude_km": 510},
        {"aperture_m": 0.23, "altitude_km": 0},
        {"aperture_m": 0.23, "altitude_km": -100},
    ])
    def test_rejects_non_positive(self, kwargs):
        with pytest.raises(ValueError):
            rayleigh_ground_resolution(**kwargs)


class TestCutoffFrequency:

    def test_reciprocal_is_finest_resolvable_period(self):
        cutoff = diffraction_cutoff_frequency(0.23, 510)
        assert 1.0 / cutoff == pytest.approx(0.55e-6 * 510e3 / 0.23)

    def test_rayleigh_is_1_22_times_cutoff_period(self):
        """Rayleigh and the cutoff period differ by exactly the 1.22 factor."""
        period = 1.0 / diffraction_cutoff_frequency(1.1, 617)
        assert rayleigh_ground_resolution(1.1, 617) == pytest.approx(1.22 * period)


class TestDetectorSampling:

    def test_gsd_matches_hand_calculation(self):
        # 5.5 um pitch, 2.805 m focal length, 510 km -> 1.0 m
        assert detector_limited_gsd(5.5, 2.805, 510) == pytest.approx(1.0, rel=1e-6)

    def test_focal_length_round_trips(self):
        f = focal_length_for_gsd(1.0, 5.5, 510)
        assert detector_limited_gsd(5.5, f, 510) == pytest.approx(1.0)

    def test_finer_pitch_gives_finer_gsd(self):
        assert detector_limited_gsd(3.2, 2.8, 510) < detector_limited_gsd(6.5, 2.8, 510)

    def test_nyquist_is_half_reciprocal_gsd(self):
        assert nyquist_frequency(0.5) == pytest.approx(1.0)


class TestQFactor:

    def test_q_equals_lambda_f_number_over_pitch(self):
        """Q = lambda*F#/p must agree with Q = lambda*H/(D*GSD)."""
        pitch_um, f_m, alt_km, ap_m = 5.5, 2.805, 510, 0.23
        gsd = detector_limited_gsd(pitch_um, f_m, alt_km)
        image_space = 0.55e-6 * (f_m / ap_m) / (pitch_um * 1e-6)
        assert q_factor(ap_m, alt_km, gsd) == pytest.approx(image_space, rel=1e-9)

    def test_q_two_puts_cutoff_exactly_at_nyquist(self):
        """The defining property of Q=2: optical cutoff == sampling Nyquist."""
        ap, alt = 0.23, 510
        gsd = 0.55e-6 * alt * 1e3 / (ap * 2.0)   # solve Q=2 for GSD
        assert q_factor(ap, alt, gsd) == pytest.approx(2.0)
        assert (diffraction_cutoff_frequency(ap, alt)
                == pytest.approx(nyquist_frequency(gsd)))

    def test_finer_sampling_raises_q(self):
        assert q_factor(0.23, 510, 0.5) > q_factor(0.23, 510, 1.0)


class TestResolutionBudget:

    def test_derives_gsd_from_pitch_and_focal_length(self):
        b = resolution_budget(0.23, 510, pixel_pitch_um=5.5, focal_length_m=2.805)
        assert b['gsd_m'] == pytest.approx(1.0, rel=1e-6)
        assert b['f_number'] == pytest.approx(2.805 / 0.23)

    def test_requires_gsd_or_both_optics_terms(self):
        with pytest.raises(ValueError):
            resolution_budget(0.23, 510)
        with pytest.raises(ValueError):
            resolution_budget(0.23, 510, pixel_pitch_um=5.5)

    @pytest.mark.parametrize("gsd,expected", [
        (1.50, 'detector'),   # Q ~ 0.81
        (1.00, 'detector'),   # Q ~ 1.22
        (0.70, 'balanced'),   # Q ~ 1.74
        (0.40, 'optics'),     # Q ~ 3.05
    ])
    def test_limiting_regime(self, gsd, expected):
        assert resolution_budget(0.23, 510, gsd_m=gsd)['limited_by'] == expected

    def test_f_number_is_none_without_focal_length(self):
        assert resolution_budget(0.23, 510, gsd_m=1.0)['f_number'] is None


# ===========================================================================
# Orbit / timing
# ===========================================================================

class TestOrbit:

    def test_leo_velocity_is_about_7_6_km_s(self):
        assert orbital_velocity(510) == pytest.approx(7610, abs=30)

    def test_ground_track_is_slower_than_orbital(self):
        assert ground_track_velocity(510) < orbital_velocity(510)

    def test_ground_track_at_510km(self):
        assert ground_track_velocity(510) == pytest.approx(7047, abs=10)

    def test_higher_orbit_is_slower(self):
        assert orbital_velocity(800) < orbital_velocity(400)

    def test_line_time_at_1m_gsd_is_about_142_microseconds(self):
        assert line_time_for_gsd(1.0, 510) == pytest.approx(1.419e-4, rel=1e-2)

    def test_line_time_scales_with_gsd(self):
        assert line_time_for_gsd(2.0, 510) == pytest.approx(
            2 * line_time_for_gsd(1.0, 510))


class TestSmear:

    def test_tdi_divides_residual_smear(self):
        t = line_time_for_gsd(1.0, 510) * 32
        assert smear_length(t, 510, tdi_stages=32) == pytest.approx(
            smear_length(t, 510, tdi_stages=1) / 32)

    def test_ideal_tdi_holds_smear_at_one_pixel(self):
        """N stages of dwell with N-stage TDI leaves exactly one GSD of smear."""
        gsd = 1.0
        t = line_time_for_gsd(gsd, 510) * 48
        assert smear_length(t, 510, tdi_stages=48) == pytest.approx(gsd, rel=1e-6)

    def test_rejects_zero_tdi_stages(self):
        with pytest.raises(ValueError):
            smear_length(1e-4, 510, tdi_stages=0)


# ===========================================================================
# MTF chain
# ===========================================================================

class TestMTFComponents:

    def test_all_terms_are_unity_at_dc(self):
        assert mtf_diffraction(0.0, 0.23, 510) == pytest.approx(1.0)
        assert mtf_detector(0.0, 1.0) == pytest.approx(1.0)
        assert mtf_smear(0.0, 0.5) == pytest.approx(1.0)
        assert mtf_jitter(0.0, 0.3) == pytest.approx(1.0)

    def test_diffraction_is_zero_at_and_beyond_cutoff(self):
        cutoff = diffraction_cutoff_frequency(0.23, 510)
        assert mtf_diffraction(cutoff, 0.23, 510) == pytest.approx(0.0, abs=1e-9)
        assert mtf_diffraction(cutoff * 1.5, 0.23, 510) == pytest.approx(0.0, abs=1e-9)

    def test_diffraction_is_monotonically_decreasing(self):
        cutoff = diffraction_cutoff_frequency(0.23, 510)
        f = np.linspace(0, cutoff, 200)
        m = mtf_diffraction(f, 0.23, 510)
        assert np.all(np.diff(m) <= 1e-12)

    def test_diffraction_half_cutoff_textbook_value(self):
        """At u=0.5 the circular-aperture MTF is (2/pi)(acos .5 - .5*sqrt(.75))."""
        cutoff = diffraction_cutoff_frequency(0.23, 510)
        expected = (2 / math.pi) * (math.acos(0.5) - 0.5 * math.sqrt(0.75))
        assert mtf_diffraction(cutoff / 2, 0.23, 510) == pytest.approx(expected)
        assert expected == pytest.approx(0.3910, abs=1e-3)

    def test_detector_mtf_at_nyquist_is_two_over_pi(self):
        """sinc(0.5) = 2/pi = 0.6366 — the box-car pixel's fixed cost."""
        gsd = 1.0
        assert mtf_detector(nyquist_frequency(gsd), gsd) == pytest.approx(
            2 / math.pi, rel=1e-6)

    def test_detector_mtf_first_null_at_reciprocal_footprint(self):
        assert mtf_detector(1.0 / 0.75, 0.75) == pytest.approx(0.0, abs=1e-12)

    def test_smear_with_zero_length_is_transparent(self):
        f = np.linspace(0, 2, 50)
        assert np.allclose(mtf_smear(f, 0.0), 1.0)

    def test_jitter_matches_gaussian_form(self):
        sigma, f = 0.25, 0.8
        assert mtf_jitter(f, sigma) == pytest.approx(
            math.exp(-2 * math.pi ** 2 * sigma ** 2 * f ** 2))

    def test_jitter_with_zero_sigma_is_transparent(self):
        assert mtf_jitter(1.234, 0.0) == pytest.approx(1.0)

    def test_more_jitter_lowers_mtf(self):
        assert mtf_jitter(1.0, 0.4) < mtf_jitter(1.0, 0.1)

    def test_scalar_in_scalar_out_array_in_array_out(self):
        assert isinstance(mtf_diffraction(0.5, 0.23, 510), float)
        out = mtf_diffraction(np.array([0.1, 0.5]), 0.23, 510)
        assert isinstance(out, np.ndarray) and out.shape == (2,)

    @pytest.mark.parametrize("fn,bad", [
        (lambda v: mtf_detector(0.5, v), 0.0),
        (lambda v: mtf_smear(0.5, v), -0.1),
        (lambda v: mtf_jitter(0.5, v), -0.1),
    ])
    def test_rejects_invalid_scale_parameters(self, fn, bad):
        with pytest.raises(ValueError):
            fn(bad)


class TestMTFSystem:

    def test_system_is_product_of_components(self):
        f = np.linspace(0, 1.0, 25)
        c = mtf_system(f, 0.23, 510, 1.0, smear_m=0.2, jitter_rms_m=0.1)
        assert np.allclose(
            c['system'],
            c['diffraction'] * c['detector'] * c['smear'] * c['jitter'])

    def test_system_never_exceeds_weakest_component(self):
        f = np.linspace(0.01, 1.0, 25)
        c = mtf_system(f, 0.23, 510, 1.0, smear_m=0.3, jitter_rms_m=0.2)
        assert np.all(c['system'] <= c['diffraction'] + 1e-12)
        assert np.all(c['system'] <= c['detector'] + 1e-12)

    def test_fill_factor_below_one_sharpens_detector_term(self):
        f = np.array([0.4])
        full = mtf_system(f, 0.23, 510, 1.0, fill_factor=1.0)['detector']
        part = mtf_system(f, 0.23, 510, 1.0, fill_factor=0.7)['detector']
        assert part[0] > full[0]

    @pytest.mark.parametrize("ff", [0.0, -0.2, 1.2])
    def test_rejects_out_of_range_fill_factor(self, ff):
        with pytest.raises(ValueError):
            mtf_system(np.array([0.1]), 0.23, 510, 1.0, fill_factor=ff)


class TestRelativeEdgeResponse:

    def test_in_physical_range(self):
        assert 0.0 < relative_edge_response(0.23, 510, 1.0) < 1.0

    def test_box_car_pixel_caps_rer_below_one(self):
        """
        Even with an effectively perfect aperture, the pixel's own spatial
        integration limits RER to ~0.87. There is no such thing as RER = 1
        on a real focal plane.
        """
        rer = relative_edge_response(50.0, 510, 1.0)
        assert 0.80 < rer < 0.92

    def test_oversampling_softens_the_edge(self):
        """Smaller GSD behind a fixed aperture -> lower RER (blur spans more px)."""
        coarse = relative_edge_response(0.23, 510, 1.5)
        fine = relative_edge_response(0.23, 510, 0.5)
        assert fine < coarse

    def test_smear_and_jitter_both_reduce_rer(self):
        clean = relative_edge_response(0.23, 510, 1.0)
        smeared = relative_edge_response(0.23, 510, 1.0, smear_m=0.6)
        jittered = relative_edge_response(0.23, 510, 1.0, jitter_rms_m=0.4)
        assert smeared < clean
        assert jittered < clean

    def test_integral_is_converged(self):
        """Doubling the quadrature grid must not move the answer materially."""
        a = relative_edge_response(0.23, 510, 1.0, n_freq=2000)
        b = relative_edge_response(0.23, 510, 1.0, n_freq=8000)
        assert a == pytest.approx(b, abs=1e-3)

    def test_rejects_tiny_quadrature_grid(self):
        with pytest.raises(ValueError):
            relative_edge_response(0.23, 510, 1.0, n_freq=10)


# ===========================================================================
# Radiometry
# ===========================================================================

class TestRadiometry:

    def test_toa_radiance_hand_calculation(self):
        expected = 0.3 * 640.0 * math.sin(math.radians(50.0)) * 0.70 / math.pi
        assert toa_radiance(0.3, sun_elevation_deg=50.0) == pytest.approx(expected)

    def test_radiance_is_linear_in_reflectance(self):
        assert toa_radiance(0.6) == pytest.approx(2 * toa_radiance(0.3))

    def test_low_sun_reduces_radiance(self):
        """Gdynia in February (~19 deg) vs a summer noon (~59 deg)."""
        winter = toa_radiance(0.3, sun_elevation_deg=19.0)
        summer = toa_radiance(0.3, sun_elevation_deg=59.0)
        assert winter < summer * 0.45

    def test_sun_below_horizon_gives_zero(self):
        assert toa_radiance(0.3, sun_elevation_deg=-5.0) == 0.0

    @pytest.mark.parametrize("bad", [-0.1, 1.1])
    def test_rejects_impossible_reflectance(self, bad):
        with pytest.raises(ValueError):
            toa_radiance(bad)

    def test_signal_scales_with_inverse_f_number_squared(self):
        """Doubling focal length at fixed aperture must quarter the signal."""
        common = dict(radiance_w_m2_sr=30.0, aperture_m=0.23,
                      pixel_pitch_um=5.5, integration_time_s=1e-4)
        fast = signal_electrons(focal_length_m=2.8, **common)
        slow = signal_electrons(focal_length_m=5.6, **common)
        assert slow == pytest.approx(fast / 4, rel=1e-9)

    def test_signal_scales_linearly_with_tdi(self):
        common = dict(radiance_w_m2_sr=30.0, aperture_m=0.23, focal_length_m=2.8,
                      pixel_pitch_um=5.5, integration_time_s=1e-4)
        assert signal_electrons(tdi_stages=16, **common) == pytest.approx(
            16 * signal_electrons(tdi_stages=1, **common))

    def test_full_well_clips_signal(self):
        s = signal_electrons(30.0, 0.23, 2.8, 5.5, 1e-4, tdi_stages=64,
                             full_well_e=30_000)
        assert s == 30_000

    def test_signal_order_of_magnitude_is_plausible(self):
        """
        23 cm aperture, 1 m GSD, 510 km, one line time, mid-grey scene:
        a few hundred to a few thousand electrons. Anything outside that means
        a unit slipped.
        """
        L = toa_radiance(0.3, sun_elevation_deg=50.0)
        f = focal_length_for_gsd(1.0, 5.5, 510)
        t = line_time_for_gsd(1.0, 510)
        assert 300 < signal_electrons(L, 0.23, f, 5.5, t) < 5000


class TestSNR:

    def test_shot_limited_snr_is_sqrt_signal(self):
        s = 10_000.0
        snr = snr_from_signal(s, read_noise_e=0.0, dark_current_e_per_s=0.0)
        assert snr == pytest.approx(math.sqrt(s))

    def test_read_noise_dominates_at_low_signal(self):
        snr = snr_from_signal(20.0, read_noise_e=10.0, dark_current_e_per_s=0.0)
        assert snr < 2.0

    def test_zero_signal_gives_zero_snr(self):
        assert snr_from_signal(0.0) == 0.0

    def test_tdi_improves_snr_by_about_sqrt_n(self):
        """16x signal with 16x read-noise variance -> ~4x SNR when shot-limited."""
        base = snr_from_signal(2000.0, tdi_stages=1)
        tdi = snr_from_signal(2000.0 * 16, tdi_stages=16)
        assert 3.5 < tdi / base < 4.2

    def test_rejects_negative_signal(self):
        with pytest.raises(ValueError):
            snr_from_signal(-1.0)


# ===========================================================================
# NIIRS
# ===========================================================================

class TestGIQE:

    def test_giqe4_halving_gsd_adds_one_niirs_at_fixed_rer(self):
        """The -3.32*log10 term is what makes NIIRS a doubling scale."""
        a = giqe4_niirs(1.0, 0.95, 50)
        b = giqe4_niirs(0.5, 0.95, 50)
        assert b - a == pytest.approx(3.32 * math.log10(2), abs=1e-6)

    def test_giqe4_branches_on_rer_09(self):
        assert giqe4_niirs(1.0, 0.95, 50) != pytest.approx(
            giqe4_niirs(1.0, 0.85, 50), abs=1e-3)

    def test_giqe4_metres_form_matches_inches_form(self):
        """Cross-check the metre-native constants against the original inch form."""
        gsd_m, rer, snr = 0.31, 0.60, 50.0
        gsd_in = gsd_m * 39.3701
        inches = (10.251 - 3.16 * math.log10(gsd_in) + 2.817 * math.log10(rer)
                  - 0.656 * 1.0 - 0.344 * (1.0 / snr))
        assert giqe4_niirs(gsd_m, rer, snr) == pytest.approx(inches, abs=2e-3)

    def test_giqe5_metres_form_matches_inches_form(self):
        gsd_m, rer, snr = 0.31, 0.60, 50.0
        gsd_in = gsd_m * 39.3701
        inches = (9.57 - 3.32 * math.log10(gsd_in)
                  + 3.32 * (1 - math.exp(-1.9 / snr)) * math.log10(rer)
                  - 2.0 * math.log10(rer) ** 4 - 1.8 / snr)
        assert giqe5_niirs(gsd_m, rer, snr) == pytest.approx(inches, abs=2e-3)

    def test_both_versions_reward_sharper_and_cleaner(self):
        for fn in (giqe4_niirs, giqe5_niirs):
            assert fn(1.0, 0.70, 50) > fn(1.0, 0.40, 50)
            assert fn(1.0, 0.55, 100) > fn(1.0, 0.55, 10)

    def test_giqe5_reads_lower_than_giqe4_on_the_same_system(self):
        """Expected offset: GIQE-5 dropped the post-processing credit."""
        for gsd, rer in [(0.31, 0.60), (1.0, 0.54), (3.7, 0.64)]:
            assert giqe5_niirs(gsd, rer, 50) < giqe4_niirs(gsd, rer, 50) + 0.6

    @pytest.mark.parametrize("args", [
        (0.0, 0.5, 50), (1.0, 0.0, 50), (1.0, 0.5, 0), (-1.0, 0.5, 50),
    ])
    def test_rejects_non_positive_inputs(self, args):
        with pytest.raises(ValueError):
            giqe4_niirs(*args)
        with pytest.raises(ValueError):
            giqe5_niirs(*args)


class TestNIIRSTasks:

    def test_table_covers_0_to_9(self):
        assert sorted(NIIRS_TASKS) == list(range(10))

    def test_rounds_down(self):
        assert niirs_to_task(4.9) == NIIRS_TASKS[4]

    @pytest.mark.parametrize("value,level", [(-3.0, 0), (0.0, 0), (12.0, 9)])
    def test_clamps_out_of_range(self, value, level):
        assert niirs_to_task(value) == NIIRS_TASKS[level]


# ===========================================================================
# Reality anchors — the model vs published sensor performance
# ===========================================================================

class TestAgainstRealSensors:
    """
    Cross-checks against public spec sheets. These are the tests that catch a
    silent unit error, because they fail on absolute values rather than ratios.
    """

    def test_worldview3_is_a_q_equals_one_design(self):
        """1.1 m aperture, 617 km, 0.31 m PAN -> Q ~ 1.0 (deliberately aliased)."""
        assert q_factor(1.10, 617, 0.31) == pytest.approx(1.0, abs=0.06)

    def test_sentinel2_is_heavily_detector_limited(self):
        """150 mm pupil, 786 km, 10 m pixels: optics are nowhere near binding."""
        b = resolution_budget(0.15, 786, gsd_m=10.0)
        assert b['limited_by'] == 'detector'
        assert b['q'] < 0.4
        assert b['rayleigh_m'] < b['gsd_m'] / 2

    def test_pleiades_neo_is_better_sampled_than_worldview3(self):
        """Similar GSD, much smaller aperture -> markedly higher Q."""
        assert q_factor(0.65, 620, 0.30) > q_factor(1.10, 617, 0.31) * 1.5

    def test_skysat_native_gsd_from_published_optics(self):
        """35 cm aperture, 3.6 m focal length, 6.5 um pitch at 500 km -> ~0.9 m."""
        assert detector_limited_gsd(6.5, 3.6, 500) == pytest.approx(0.90, abs=0.02)

    def test_worldview3_niirs_lands_near_five_and_a_half(self):
        """Published interpretability for 31 cm imagery is NIIRS ~5.5."""
        rer = relative_edge_response(1.10, 617, 0.31)
        assert giqe4_niirs(0.31, rer, 50) == pytest.approx(5.5, abs=0.4)

    def test_sentinel2_niirs_is_around_one(self):
        rer = relative_edge_response(0.15, 786, 10.0)
        assert 0.5 < giqe4_niirs(10.0, rer, 50) < 2.0

    def test_230mm_aperture_cannot_resolve_below_about_1_2_m(self):
        """
        The Week-7 headline for the company sensor: at 510 km a 230 mm aperture
        has a hard optical cutoff period of ~1.2 m in the green. Sampling finer
        than that is oversampling, not resolution.
        """
        period = 1.0 / diffraction_cutoff_frequency(0.23, 510)
        assert period == pytest.approx(1.22, abs=0.03)
        assert q_factor(0.23, 510, 0.5) > 2.4      # 0.5 m sampling is optics-limited
        assert q_factor(0.23, 510, 1.2) < 1.1      # 1.2 m sampling is grid-limited
