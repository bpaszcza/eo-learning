"""
utils/sensor_functions.py
==========================
Pure functions for the electro-optical sensor / image-chain study (Week 7).

Covers the four links of the EO image chain, in the order they degrade a scene:

  1. Optics       — diffraction limit, cutoff frequency, Q factor
  2. Sampling     — detector-limited GSD, Nyquist, line time / smear budget
  3. MTF chain    — diffraction x detector x smear x jitter, and the RER
                    (relative edge response) that falls out of it
  4. Radiometry   — TOA radiance -> focal-plane irradiance -> electrons -> SNR
  5. Interpretability — GIQE-4 / GIQE-5 NIIRS from (GSD, RER, SNR)

Everything is SI internally.  Public functions take the units a spec sheet
uses (mm, km, um, nm) and convert at the boundary, because that is where the
mistakes happen.

All functions are pure — no plotting, no I/O, no globals — so they can be
imported and unit-tested independently.

Intended import:
    from utils.sensor_functions import (
        rayleigh_ground_resolution, diffraction_cutoff_frequency,
        detector_limited_gsd, q_factor, resolution_budget,
        ground_track_velocity, line_time_for_gsd, smear_length,
        mtf_diffraction, mtf_detector, mtf_smear, mtf_jitter, mtf_system,
        relative_edge_response,
        toa_radiance, signal_electrons, snr_from_signal,
        giqe4_niirs, giqe5_niirs, niirs_to_task,
    )

References
----------
GIQE-4  : Leachtenauer et al. (1997), coefficients as re-stated for GSD in
          metres by Blanchard et al., ISPRS Annals IV-2/W5 (2019).
GIQE-5  : Harrington & Blanchard (2015), same ISPRS restatement.
MTF forms: Goodman, *Introduction to Fourier Optics*; Holst, *Electro-Optical
          Imaging System Performance*.
"""

import math

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

R_EARTH_M = 6_371_000.0          # mean Earth radius [m]
MU_EARTH = 3.986004418e14        # Earth gravitational parameter [m^3/s^2]
H_PLANCK = 6.62607015e-34        # Planck constant [J s]
C_LIGHT = 2.99792458e8           # speed of light [m/s]

# Band-integrated top-of-atmosphere solar irradiance for a broad panchromatic
# band (~450-900 nm).  Rough but defensible: the solar spectral irradiance
# averages ~1.4 W/m^2/nm across that window, times a 450 nm width.
SOLAR_IRRADIANCE_PAN_W_M2 = 640.0

DEFAULT_WAVELENGTH_UM = 0.55     # green — the usual reference for "visible"


# ===========================================================================
# 1. Optics — what the aperture alone allows
# ===========================================================================

def rayleigh_ground_resolution(
    aperture_m: float,
    altitude_km: float,
    wavelength_um: float = DEFAULT_WAVELENGTH_UM,
) -> float:
    """
    Diffraction-limited ground resolution: ``1.22 * lambda * H / D``.

    This is the Rayleigh criterion — the diameter of the first dark ring of the
    Airy pattern, projected onto the ground.  Two point sources closer together
    than this cannot be told apart no matter how fine the detector is.

    IMPORTANT — this is NOT a GSD.  GSD is a *sampling* interval (how far apart
    the pixel centres land on the ground); this is a *blur* diameter.  A system
    can, and routinely does, sample finer than its Rayleigh limit — WorldView-3
    ships 0.31 m pixels behind a ~0.38 m Rayleigh spot.  Quoting
    ``1.22*lambda*H/D`` as "the GSD" conflates the two and will make a sensor
    look worse than its data sheet.  Use :func:`resolution_budget` to see both
    limits side by side.

    Parameters
    ----------
    aperture_m : float
        Clear aperture (primary mirror) diameter [m].
    altitude_km : float
        Orbit altitude above the surface [km].
    wavelength_um : float
        Wavelength [um].  Longer wavelengths blur more — a NIR band at 0.85 um
        is ~55 % coarser than a green band at 0.55 um through the same optics.

    Returns
    -------
    float
        Rayleigh-limited ground resolution [m].
    """
    _require_positive(aperture_m=aperture_m, altitude_km=altitude_km,
                      wavelength_um=wavelength_um)
    return 1.22 * (wavelength_um * 1e-6) * (altitude_km * 1e3) / aperture_m


def diffraction_cutoff_frequency(
    aperture_m: float,
    altitude_km: float,
    wavelength_um: float = DEFAULT_WAVELENGTH_UM,
) -> float:
    """
    Optical cutoff frequency on the ground: ``D / (lambda * H)`` [cycles/m].

    Beyond this spatial frequency an incoherent circular aperture transmits
    *exactly zero* contrast.  Its reciprocal is the finest ground period that
    can appear in the image at all — a hard wall that no amount of sharpening,
    super-resolution or deep learning moves, because there is no signal there
    to restore.

    Returns
    -------
    float
        Cutoff frequency [cycles per metre on the ground].
    """
    _require_positive(aperture_m=aperture_m, altitude_km=altitude_km,
                      wavelength_um=wavelength_um)
    return aperture_m / ((wavelength_um * 1e-6) * (altitude_km * 1e3))


# ===========================================================================
# 2. Sampling — what the focal plane allows
# ===========================================================================

def detector_limited_gsd(
    pixel_pitch_um: float,
    focal_length_m: float,
    altitude_km: float,
) -> float:
    """
    Sampling-limited GSD: ``p * H / f`` (small-angle, nadir-looking).

    This is what a data sheet calls "GSD at nadir".  Off-nadir it degrades
    roughly as ``1/cos^2(theta)`` for the along-track term and ``1/cos`` across
    track; a 30 deg look angle costs you ~30-50 %.  That is why WorldView-3 is
    quoted as 0.31 m at nadir and 0.34 m at 20 deg.

    Returns
    -------
    float
        Ground sample distance [m].
    """
    _require_positive(pixel_pitch_um=pixel_pitch_um,
                      focal_length_m=focal_length_m, altitude_km=altitude_km)
    return (pixel_pitch_um * 1e-6) * (altitude_km * 1e3) / focal_length_m


def focal_length_for_gsd(
    gsd_m: float,
    pixel_pitch_um: float,
    altitude_km: float,
) -> float:
    """
    Invert :func:`detector_limited_gsd`: the focal length needed for a target GSD.

    Useful as a reality check on a bus volume — a 2.8 m focal length does not
    fold into a 12U cubesat without a Korsch or Cassegrain layout.

    Returns
    -------
    float
        Required effective focal length [m].
    """
    _require_positive(gsd_m=gsd_m, pixel_pitch_um=pixel_pitch_um,
                      altitude_km=altitude_km)
    return (pixel_pitch_um * 1e-6) * (altitude_km * 1e3) / gsd_m


def q_factor(
    aperture_m: float,
    altitude_km: float,
    gsd_m: float,
    wavelength_um: float = DEFAULT_WAVELENGTH_UM,
) -> float:
    """
    Sampling quality factor ``Q = lambda * F# / p = lambda * H / (D * GSD)``.

    Q is the single number that says whether optics or detector is in charge:

      * ``Q < 1``  — undersampled.  The optics pass frequencies the grid cannot
        represent, so they alias.  Images look crisp but contain false detail.
        Commercial VHR sensors sit here deliberately (WorldView-3 is Q ~ 1).
      * ``Q = 2``  — Nyquist-matched.  Optical cutoff lands exactly on the
        sampling Nyquist frequency: no aliasing, maximum honest information per
        pixel.  Scientific imagers aim here.
      * ``Q > 2``  — oversampled.  Extra pixels are re-measuring the same blur.
        You pay in data rate and SNR (smaller pixels collect fewer photons) and
        get no new information.

    The practical PM takeaway: below ``GSD = lambda*H/(2*D)`` a smaller pixel
    buys pixels, not resolution.

    Returns
    -------
    float
        Q factor [dimensionless].
    """
    _require_positive(aperture_m=aperture_m, altitude_km=altitude_km,
                      gsd_m=gsd_m, wavelength_um=wavelength_um)
    return ((wavelength_um * 1e-6) * (altitude_km * 1e3)
            / (aperture_m * gsd_m))


def nyquist_frequency(gsd_m: float) -> float:
    """Sampling Nyquist frequency ``1/(2*GSD)`` [cycles/m on the ground]."""
    _require_positive(gsd_m=gsd_m)
    return 1.0 / (2.0 * gsd_m)


def resolution_budget(
    aperture_m: float,
    altitude_km: float,
    gsd_m: float = None,
    pixel_pitch_um: float = None,
    focal_length_m: float = None,
    wavelength_um: float = DEFAULT_WAVELENGTH_UM,
) -> dict:
    """
    Put the optical and sampling limits side by side and say which one binds.

    Supply the GSD directly, or supply ``pixel_pitch_um`` + ``focal_length_m``
    and it will be derived.  Everything else follows.

    Returns
    -------
    dict
        Keys: ``gsd_m``, ``rayleigh_m``, ``cutoff_period_m``,
        ``cutoff_freq_cy_per_m``, ``nyquist_cy_per_m``, ``q``, ``f_number``
        (None if focal length not given), ``limited_by``
        (``'optics'`` | ``'detector'`` | ``'balanced'``).

    Notes
    -----
    ``limited_by`` is read off Q, not off a comparison of the two lengths,
    because Q is the dimensionless form of exactly that comparison and has
    conventional thresholds attached to it.  Q < 1.4 -> the grid is the weak
    link (aliasing); Q > 2.4 -> the optics are (blur spread over many pixels).
    """
    if gsd_m is None:
        if pixel_pitch_um is None or focal_length_m is None:
            raise ValueError(
                "Give either gsd_m, or both pixel_pitch_um and focal_length_m."
            )
        gsd_m = detector_limited_gsd(pixel_pitch_um, focal_length_m, altitude_km)

    cutoff = diffraction_cutoff_frequency(aperture_m, altitude_km, wavelength_um)
    q = q_factor(aperture_m, altitude_km, gsd_m, wavelength_um)

    if q < 1.4:
        limited_by = 'detector'
    elif q > 2.4:
        limited_by = 'optics'
    else:
        limited_by = 'balanced'

    return {
        'gsd_m': gsd_m,
        'rayleigh_m': rayleigh_ground_resolution(aperture_m, altitude_km,
                                                 wavelength_um),
        'cutoff_period_m': 1.0 / cutoff,
        'cutoff_freq_cy_per_m': cutoff,
        'nyquist_cy_per_m': nyquist_frequency(gsd_m),
        'q': q,
        'f_number': (focal_length_m / aperture_m
                     if focal_length_m is not None else None),
        'limited_by': limited_by,
    }


# ===========================================================================
# 2b. Orbit mechanics — where the integration-time budget comes from
# ===========================================================================

def orbital_velocity(altitude_km: float) -> float:
    """Circular orbital speed ``sqrt(mu / (R + h))`` [m/s]."""
    _require_positive(altitude_km=altitude_km)
    return math.sqrt(MU_EARTH / (R_EARTH_M + altitude_km * 1e3))


def ground_track_velocity(altitude_km: float) -> float:
    """
    Speed of the sub-satellite point over the ground [m/s].

    Slower than the orbital speed by ``R / (R + h)`` because the ground track
    is projected down onto a smaller sphere.  Earth's own rotation adds up to
    ~460 m/s at the equator and is ignored here (it is a ~6 % effect and
    partly cancels for a sun-synchronous descending pass).
    """
    _require_positive(altitude_km=altitude_km)
    r = R_EARTH_M + altitude_km * 1e3
    return orbital_velocity(altitude_km) * R_EARTH_M / r


def line_time_for_gsd(gsd_m: float, altitude_km: float) -> float:
    """
    Time the ground scene takes to cross one pixel: ``GSD / v_ground`` [s].

    For a pushbroom this is the line rate, and it is the *hard ceiling* on
    integration time before along-track smear exceeds one pixel.  At 510 km and
    1 m GSD it is ~142 microseconds — which is why every high-resolution
    pushbroom needs TDI (time-delay integration) to collect enough photons.

    Returns
    -------
    float
        Line time [s].
    """
    _require_positive(gsd_m=gsd_m, altitude_km=altitude_km)
    return gsd_m / ground_track_velocity(altitude_km)


def smear_length(
    integration_time_s: float,
    altitude_km: float,
    tdi_stages: int = 1,
) -> float:
    """
    Residual along-track image motion during one integration [m on ground].

    With TDI the charge packet is clocked along at the scene velocity, so the
    smear that matters is the *residual* per stage, not the total dwell.  This
    models ideal TDI: total dwell ``integration_time_s`` split over
    ``tdi_stages``, each stage contributing ``v * t / N`` of uncompensated
    motion.  Real TDI adds a clock-rate mismatch term this ignores.

    Returns
    -------
    float
        Smear length [m].
    """
    _require_positive(integration_time_s=integration_time_s,
                      altitude_km=altitude_km)
    if tdi_stages < 1:
        raise ValueError(f"tdi_stages must be >= 1, got {tdi_stages}")
    return ground_track_velocity(altitude_km) * integration_time_s / tdi_stages


# ===========================================================================
# 3. MTF chain
# ===========================================================================

def mtf_diffraction(
    freq_cy_per_m,
    aperture_m: float,
    altitude_km: float,
    wavelength_um: float = DEFAULT_WAVELENGTH_UM,
):
    """
    Incoherent MTF of an unobscured circular aperture.

    ``MTF(u) = (2/pi) * (acos(u) - u*sqrt(1-u^2))``, ``u = f / f_cutoff``,
    zero for ``u >= 1``.

    A central obscuration (every Cassegrain/Korsch has one) pushes mid
    frequencies down by roughly the obscuration area ratio while leaving the
    cutoff untouched; that refinement is deliberately left out here.

    Parameters
    ----------
    freq_cy_per_m : float or array_like
        Ground spatial frequency [cycles/m].

    Returns
    -------
    float or ndarray
        MTF in [0, 1], same shape as the input.
    """
    f = np.asarray(freq_cy_per_m, dtype=float)
    cutoff = diffraction_cutoff_frequency(aperture_m, altitude_km, wavelength_um)
    u = np.clip(np.abs(f) / cutoff, 0.0, 1.0)
    mtf = (2.0 / np.pi) * (np.arccos(u) - u * np.sqrt(1.0 - u ** 2))
    return _match_scalar(freq_cy_per_m, mtf)


def mtf_detector(freq_cy_per_m, footprint_m: float):
    """
    MTF of a square pixel integrating over its ground footprint: ``|sinc(w f)|``.

    ``footprint_m`` is the pixel's ground footprint, which equals the GSD for a
    100 % fill factor and contiguous sampling.  At Nyquist this term alone is
    already down to 0.637 — the detector, not the optics, is usually what
    softens a wide-swath imager.

    Note ``sinc`` here is the *normalised* sinc, ``sin(pi x)/(pi x)``, matching
    ``np.sinc``.
    """
    _require_positive(footprint_m=footprint_m)
    f = np.asarray(freq_cy_per_m, dtype=float)
    mtf = np.abs(np.sinc(f * footprint_m))
    return _match_scalar(freq_cy_per_m, mtf)


def mtf_smear(freq_cy_per_m, smear_m: float):
    """
    MTF of linear image motion of length ``smear_m``: ``|sinc(s f)|``.

    Same functional form as the detector term because both are a box-car
    average — one over space, one over time.
    """
    if smear_m < 0:
        raise ValueError(f"smear_m must be >= 0, got {smear_m}")
    f = np.asarray(freq_cy_per_m, dtype=float)
    mtf = np.abs(np.sinc(f * smear_m)) if smear_m > 0 else np.ones_like(f)
    return _match_scalar(freq_cy_per_m, mtf)


def mtf_jitter(freq_cy_per_m, jitter_rms_m: float):
    """
    MTF of random (Gaussian) line-of-sight jitter: ``exp(-2 pi^2 sigma^2 f^2)``.

    ``jitter_rms_m`` is the 1-sigma pointing wander projected onto the ground
    during one integration.  This term is the usual reason a smallsat
    underperforms its optical design: reaction-wheel imbalance at a few tens of
    microradians RMS is tens of centimetres on the ground from 500 km.
    """
    if jitter_rms_m < 0:
        raise ValueError(f"jitter_rms_m must be >= 0, got {jitter_rms_m}")
    f = np.asarray(freq_cy_per_m, dtype=float)
    mtf = np.exp(-2.0 * np.pi ** 2 * jitter_rms_m ** 2 * f ** 2)
    return _match_scalar(freq_cy_per_m, mtf)


def mtf_system(
    freq_cy_per_m,
    aperture_m: float,
    altitude_km: float,
    gsd_m: float,
    wavelength_um: float = DEFAULT_WAVELENGTH_UM,
    smear_m: float = 0.0,
    jitter_rms_m: float = 0.0,
    fill_factor: float = 1.0,
) -> dict:
    """
    Multiply the MTF chain together and return every component.

    MTFs cascade by multiplication because each stage is a convolution in the
    spatial domain and they are (assumed) independent.  That is also why the
    chain is unforgiving: four terms of 0.8 give 0.41, not 0.8.

    ``fill_factor`` scales the pixel's *linear* active width relative to the
    pitch (1.0 = fully contiguous). Microlenses usually get you close to 1.0;
    a lower value sharpens the detector term at the cost of photons.

    Returns
    -------
    dict
        ``{'freq', 'diffraction', 'detector', 'smear', 'jitter', 'system'}``,
        each an ndarray over the input frequencies.
    """
    if not 0 < fill_factor <= 1.0:
        raise ValueError(f"fill_factor must be in (0, 1], got {fill_factor}")

    f = np.atleast_1d(np.asarray(freq_cy_per_m, dtype=float))
    diff = np.atleast_1d(mtf_diffraction(f, aperture_m, altitude_km, wavelength_um))
    det = np.atleast_1d(mtf_detector(f, gsd_m * fill_factor))
    sm = np.atleast_1d(mtf_smear(f, smear_m))
    jit = np.atleast_1d(mtf_jitter(f, jitter_rms_m))

    return {
        'freq': f,
        'diffraction': diff,
        'detector': det,
        'smear': sm,
        'jitter': jit,
        'system': diff * det * sm * jit,
    }


def relative_edge_response(
    aperture_m: float,
    altitude_km: float,
    gsd_m: float,
    wavelength_um: float = DEFAULT_WAVELENGTH_UM,
    smear_m: float = 0.0,
    jitter_rms_m: float = 0.0,
    fill_factor: float = 1.0,
    n_freq: int = 4000,
) -> float:
    """
    Relative Edge Response — the sharpness term GIQE actually eats.

    RER is the rise of the normalised edge response across one pixel:
    ``ER(+GSD/2) - ER(-GSD/2)``.  A perfect step edge gives 1.0; real spaceborne
    systems land between ~0.3 (soft, oversampled) and ~0.6 (crisp, Q ~ 1).

    Computed here by integrating the system MTF rather than by simulating an
    edge, using the standard result that for a symmetric PSF

        ER(x) = 0.5 + (1/pi) * INT_0^inf MTF(f) * sin(2 pi f x) / f  df

    so the two half-pixel samples differ by

        RER = (2/pi) * INT_0^inf MTF(f) * sin(pi f GSD) / f  df

    The ``sin(pi f GSD)/f`` kernel is finite at f -> 0 (limit ``pi * GSD``), and
    the integral is truncated at the diffraction cutoff, beyond which the
    integrand is identically zero.

    Returns
    -------
    float
        RER, clipped to [0, 1.5] — values above 1 indicate edge overshoot from
        the sinc side lobes and are physically meaningful, not an error.
    """
    _require_positive(gsd_m=gsd_m)
    if n_freq < 100:
        raise ValueError(f"n_freq must be >= 100 for a stable integral, got {n_freq}")

    cutoff = diffraction_cutoff_frequency(aperture_m, altitude_km, wavelength_um)
    f = np.linspace(0.0, cutoff, n_freq)

    chain = mtf_system(f, aperture_m, altitude_km, gsd_m, wavelength_um,
                       smear_m, jitter_rms_m, fill_factor)
    mtf = chain['system']

    # sin(pi f G)/f  ->  pi*G as f -> 0; np.sinc handles the removable
    # singularity for us since sin(pi x)/(pi x) = sinc(x).
    kernel = np.pi * gsd_m * np.sinc(f * gsd_m)

    integral = np.trapezoid(mtf * kernel, f) if hasattr(np, 'trapezoid') \
        else np.trapz(mtf * kernel, f)
    return float(np.clip((2.0 / np.pi) * integral, 0.0, 1.5))


# ===========================================================================
# 4. Radiometry — do enough photons actually arrive?
# ===========================================================================

def toa_radiance(
    reflectance: float,
    solar_irradiance_w_m2: float = SOLAR_IRRADIANCE_PAN_W_M2,
    sun_elevation_deg: float = 50.0,
    atmospheric_transmittance: float = 0.70,
) -> float:
    """
    Band-integrated at-aperture radiance for a Lambertian surface [W/m^2/sr].

    ``L = rho * E0 * sin(elev) * tau / pi``

    Sun *elevation* is used (not zenith angle) because that is what an
    acquisition-planning tool reports.  For Gdynia (54.5 N) in early February
    the noon elevation is only ~19 deg — one reason the Week-1 Sentinel-2 scene
    is dim, and a real constraint on winter tasking of the Baltic ports.
    """
    if not 0.0 <= reflectance <= 1.0:
        raise ValueError(f"reflectance must be in [0, 1], got {reflectance}")
    if not 0.0 < atmospheric_transmittance <= 1.0:
        raise ValueError("atmospheric_transmittance must be in (0, 1]")
    if not -90.0 <= sun_elevation_deg <= 90.0:
        raise ValueError("sun_elevation_deg must be in [-90, 90]")

    sun_factor = max(0.0, math.sin(math.radians(sun_elevation_deg)))
    return (reflectance * solar_irradiance_w_m2 * sun_factor
            * atmospheric_transmittance / math.pi)


def signal_electrons(
    radiance_w_m2_sr: float,
    aperture_m: float,
    focal_length_m: float,
    pixel_pitch_um: float,
    integration_time_s: float,
    quantum_efficiency: float = 0.60,
    optics_transmittance: float = 0.85,
    center_wavelength_um: float = 0.675,
    tdi_stages: int = 1,
    full_well_e: float = None,
) -> float:
    """
    Photoelectrons collected by one pixel in one integration.

    Chain: focal-plane irradiance ``E = pi * L * tau_opt / (4 * F#^2)``, times
    pixel area and dwell time, divided by photon energy ``hc/lambda``, times QE,
    times TDI stages.

    The ``1/F#^2`` is the whole ballgame: a fast (small-F#) system is what makes
    a small aperture viable, and F# is set by ``f/D`` — so pushing GSD down by
    lengthening the focal length at fixed aperture costs signal quadratically.

    ``full_well_e``, if given, clips the result — useful for spotting that a
    64-stage TDI design saturates on bright targets like a snow-covered apron
    or a white-painted terminal roof.

    Returns
    -------
    float
        Signal [electrons per pixel per integration].
    """
    _require_positive(aperture_m=aperture_m, focal_length_m=focal_length_m,
                      pixel_pitch_um=pixel_pitch_um,
                      integration_time_s=integration_time_s,
                      center_wavelength_um=center_wavelength_um)
    if radiance_w_m2_sr < 0:
        raise ValueError("radiance_w_m2_sr must be >= 0")
    if not 0 < quantum_efficiency <= 1:
        raise ValueError("quantum_efficiency must be in (0, 1]")
    if not 0 < optics_transmittance <= 1:
        raise ValueError("optics_transmittance must be in (0, 1]")
    if tdi_stages < 1:
        raise ValueError(f"tdi_stages must be >= 1, got {tdi_stages}")

    f_number = focal_length_m / aperture_m
    e_focal = (math.pi * radiance_w_m2_sr * optics_transmittance
               / (4.0 * f_number ** 2))                     # W/m^2 at detector
    pixel_area = (pixel_pitch_um * 1e-6) ** 2               # m^2
    energy_j = e_focal * pixel_area * integration_time_s    # J per integration
    photon_energy_j = H_PLANCK * C_LIGHT / (center_wavelength_um * 1e-6)

    electrons = (energy_j / photon_energy_j) * quantum_efficiency * tdi_stages
    if full_well_e is not None:
        electrons = min(electrons, float(full_well_e))
    return electrons


def snr_from_signal(
    signal_e: float,
    read_noise_e: float = 10.0,
    dark_current_e_per_s: float = 50.0,
    integration_time_s: float = 1e-4,
    tdi_stages: int = 1,
    quantization_noise_e: float = 0.0,
) -> float:
    """
    Shot + read + dark + quantisation noise combined in quadrature.

    Read noise and dark current accumulate *per TDI stage* (each stage is a
    separate transfer and a separate integration), which is why TDI improves
    SNR as ``sqrt(N)`` in the shot-limited regime rather than linearly.

    Returns
    -------
    float
        SNR [dimensionless]. Zero if there is no signal.
    """
    if signal_e < 0:
        raise ValueError("signal_e must be >= 0")
    if tdi_stages < 1:
        raise ValueError(f"tdi_stages must be >= 1, got {tdi_stages}")
    if signal_e == 0:
        return 0.0

    dark_e = dark_current_e_per_s * integration_time_s * tdi_stages
    noise = math.sqrt(
        signal_e
        + dark_e
        + tdi_stages * read_noise_e ** 2
        + tdi_stages * quantization_noise_e ** 2
    )
    return signal_e / noise


# ===========================================================================
# 5. Interpretability — NIIRS
# ===========================================================================

def giqe4_niirs(
    gsd_m: float,
    rer: float,
    snr: float,
    edge_overshoot: float = 1.0,
    noise_gain: float = 1.0,
) -> float:
    """
    GIQE version 4, in the metres-native coefficient form.

    ``NIIRS = A + B*log10(GSD_m) + C*log10(RER) + D*H + E*(G/SNR)``

    Two coefficient sets, switched on RER — the discontinuity at RER = 0.9 is
    a known wart of GIQE-4 and one of the reasons GIQE-5 was fitted.

      RER >= 0.9 : A=4.955, B=-3.32, C=1.559, D=-0.656, E=-0.344
      RER <  0.9 : A=5.210, B=-3.16, C=2.817, D=-0.656, E=-0.344

    ``edge_overshoot`` (H) is the sharpening ringing, 1.0 for unsharpened
    imagery; ``noise_gain`` (G) is the noise amplification of that sharpening,
    also 1.0 unsharpened.

    Returns
    -------
    float
        Estimated NIIRS rating.
    """
    _require_positive(gsd_m=gsd_m, rer=rer, snr=snr)
    if rer >= 0.9:
        a, b, c = 4.955, -3.32, 1.559
    else:
        a, b, c = 5.210, -3.16, 2.817
    d, e = -0.656, -0.344
    return (a + b * math.log10(gsd_m) + c * math.log10(rer)
            + d * edge_overshoot + e * (noise_gain / snr))


def giqe5_niirs(gsd_m: float, rer: float, snr: float) -> float:
    """
    GIQE version 5 (Harrington & Blanchard, 2015), metres-native coefficients.

    ``NIIRS = 4.274 - 3.32*log10(GSD) + 3.32*(1 - exp(-1.9/SNR))*log10(RER)
              - 2.0*log10(RER)^4 - 1.8/SNR``

    Continuous in RER (no branch), and it couples RER to SNR — a sharp image
    that is noisy no longer scores as if it were clean.  It also drops the
    edge-overshoot term entirely, on the finding that sharpening does not
    genuinely add interpretability.

    Note GIQE-5 was fitted without the post-processing terms, so it reads
    ~0.3-0.5 NIIRS *lower* than GIQE-4 on the same system.  Compare like with
    like; do not mix versions inside one trade study.

    Returns
    -------
    float
        Estimated NIIRS rating.
    """
    _require_positive(gsd_m=gsd_m, rer=rer, snr=snr)
    log_rer = math.log10(rer)
    return (4.274
            - 3.32 * math.log10(gsd_m)
            + 3.32 * (1.0 - math.exp(-1.9 / snr)) * log_rer
            - 2.0 * log_rer ** 4
            - 1.8 / snr)


# NIIRS 0-9 visible-imagery task ladder, condensed from the Civil NIIRS
# Reference Guide.  Entries chosen for relevance to Use Case A (ports) and
# Use Case B (airfields).
NIIRS_TASKS = {
    0: "Interpretability precluded by obscuration or degradation.",
    1: "Detect a medium-sized port facility; distinguish taxiways from runways.",
    2: "Detect large buildings (hangars); identify a large surface ship by hull.",
    3: "Detect a helipad; identify individual tracks/rail sidings in a rail yard.",
    4: "Identify a large aircraft by type (wide-body vs narrow-body); count "
       "large ships at a quay.",
    5: "Identify a fighter aircraft by type; detect a deployed radar antenna; "
       "count containers in a stack.",
    6: "Identify automobiles as sedan vs station wagon; detect wing-mounted "
       "stores on an aircraft.",
    7: "Identify individual rail ties; detect a hand-held weapon.",
    8: "Identify rivet lines on an aircraft skin; read vehicle registration.",
    9: "Identify individual wires on a power pole.",
}


def niirs_to_task(niirs: float) -> str:
    """
    Map a NIIRS value to the representative interpretation task at that level.

    Rounds *down* — a system that scores 4.8 delivers NIIRS-4 tasks reliably and
    NIIRS-5 tasks only on good days. Values are clamped to the 0-9 table.
    """
    level = int(max(0, min(9, math.floor(niirs))))
    return NIIRS_TASKS[level]


# ===========================================================================
# Internal helpers
# ===========================================================================

def _require_positive(**kwargs) -> None:
    """Raise ValueError naming the first non-positive argument found."""
    for name, value in kwargs.items():
        if value is None or value <= 0:
            raise ValueError(f"{name} must be > 0, got {value!r}")


def _match_scalar(original, result):
    """Return a Python float if the caller passed a scalar, else the ndarray."""
    if np.isscalar(original) or (isinstance(original, np.ndarray)
                                 and original.ndim == 0):
        return float(result)
    return result
