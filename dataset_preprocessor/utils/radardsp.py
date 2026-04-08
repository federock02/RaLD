"""
================================================================================
RADAR DSP UTILITIES — dataset_preprocessor/utils/radardsp.py
================================================================================

PURPOSE:
    Low-level radar signal processing primitives for FMCW MIMO radar systems.
    Provides the mathematical building blocks called by RAEIVVmap() in
    radar_preprocessing.py: virtual array synthesis, velocity compensation,
    physical bin computation, and CFAR detection algorithms.
    All functions operate on numpy arrays and assume calibrated IQ data as input.

CONSTANTS:
    C = 299792458.0 m/s — speed of light
    NUMBER_AZIMUTH_BINS_MIN = 32   — minimum FFT size for azimuth
    NUMBER_ELEVATION_BINS_MIN = 32 — minimum FFT size for elevation
    NUMBER_DOPPLER_BINS_MIN = 16   — minimum FFT size for Doppler
    NUMBER_RANGE_BINS_MIN = 128    — minimum FFT size for range

================================================================================
FUNCTIONS — GROUPED BY PURPOSE
================================================================================

────────────────────────────────────────────────────────────────────────────────
VIRTUAL ARRAY SYNTHESIS
────────────────────────────────────────────────────────────────────────────────

virtual_array(adc_samples, txl, rxl)
    Constructs the virtual aperture from physical TX/RX antenna measurements.

    The MIMO virtual array concept: in TDM-MIMO, each TX-RX pair (i,j) acts
    as a monostatic radar at the midpoint between TX_i and RX_j, called the
    virtual phase center. Its position in the antenna grid is:
        virtual_pos(i,j) = (txl[i].az + rxl[j].az, txl[i].el + rxl[j].el)
    in units of half-wavelengths. With Ntx=3 TX and Nrx=4 RX, this creates
    12 virtual elements whose positions span a 2D aperture for simultaneous
    azimuth and elevation resolution.

    Implementation: iterates over all (TX, RX) pairs and accumulates each
    pair's contribution at its virtual position in the output array. When
    multiple pairs map to the same position (spatial overlap), their signals
    are summed coherently, effectively increasing SNR at that position.

    Input:  adc_samples (Ntx, Nrx, Nc, Ns) complex
    Output: va (Nel, Naz, Nc, Ns) complex
        Nel = max(txl.el) + max(rxl.el) + 1  — virtual elevation extent
        Naz = max(txl.az) + max(rxl.az) + 1  — virtual azimuth extent
    NOTE: txl and rxl rows are structured as [antenna_idx, azimuth, elevation]
    in half-wavelength grid units.

steering_matrix(txl, rxl, az, el)
    Computes the array steering vector matrix for arbitrary (az, el) angles.
    Used for model-based beamforming (not used in RAEIVVmap which uses FFT
    beamforming instead, but available for MVDR or Capon beamformers).
    The steering vector for virtual element at (laz, lel) and angle (az, el):
        s = exp(j*π*(laz*cos(az)*sin(el) + lel*cos(el)))
    This is the standard narrowband far-field steering vector where element
    positions are normalized to half-wavelength units.

────────────────────────────────────────────────────────────────────────────────
VELOCITY COMPENSATION
────────────────────────────────────────────────────────────────────────────────

velocity_compensation(ntx, nc)
    Generates the TDM-MIMO phase correction matrix applied after Doppler FFT.

    Problem: In TDM-MIMO, TX antenna i fires during chirps [i, i+Ntx, i+2*Ntx, ...].
    Between consecutive chirps of the same TX, the target moves by v*Tc meters
    (Tc = chirp repetition interval), inducing a phase shift of:
        φ = 2π * (2v/λ) * Tc
    But between consecutive chirps in the TDM sequence (fired by different TXs),
    the inter-chirp interval is still Tc, so the Doppler phase accumulates
    uniformly across all chirps regardless of which TX fired. This causes TX_i's
    contribution to appear at a Doppler frequency offset of i/Ntx relative to
    TX_0, breaking the coherence needed for virtual array beamforming.

    Correction: multiply each TX channel i's chirp samples by:
        vcomp[i,c] = exp(-j*2π * (i*c) / (Ntx*Nc))
    where c is the chirp index centered at 0 (range: [-Nc/2, Nc/2)).
    This is a linear phase ramp in chirp index, equivalent to a Doppler shift
    of -i/Ntx bins, exactly canceling the TDM-induced offset.

    Implementation:
        tl = [0, 1, ..., Ntx-1]
        cl = [-Nc/2, ..., Nc/2-1]
        tcl = kron(tl, cl) / (Ntx * Nc)        — outer product / normalization
        vcomp = exp(-2j*π*tcl).reshape(Ntx, 1, Nc, 1)
    Shape (Ntx, 1, Nc, 1) broadcasts correctly against (Ntx, Nrx, Nc, Nr).

────────────────────────────────────────────────────────────────────────────────
PHYSICAL BIN COMPUTATION
────────────────────────────────────────────────────────────────────────────────

_get_bins(ns, nc, na, ne, radar_config)
    Computes the physical axis values (meters, m/s, radians) for each FFT bin.
    Called in RAEIVVmap to convert Doppler bin indices to physical velocities.

    Range bins (get_range_bins):
        rmax = Fs * C / (2 * Kr)      — maximum unambiguous range
        rres = rmax / ns              — range resolution per bin
        rbins = [0, rres, 2*rres, ..., rmax)   in meters

    Velocity bins (get_velocity_bins):
        vmax = C / (fstart * 4 * Tc * Ntx)   — maximum unambiguous velocity
        vres = 2*vmax / nv
        vbins = [-vmax, ..., +vmax)   in m/s
        Negative = approaching, positive = receding.
        The 1/(Ntx) factor in vmax accounts for the effective PRF reduction
        in TDM-MIMO — each TX fires at 1/Ntx of the full chirp rate.

    Azimuth bins:
        d = 0.5 * (f_center / F_design)   — element spacing normalized to λ/2
        AZIMUTH_FOV from config in radians
        abins = -arcsin(spatial_freq / (2π*d))   in radians
        Negated to match the sign convention in cartesian2polar() in lidar.py.

    Elevation bins: same formula as azimuth with ELEVATION_FOV.

get_max_range(fs, fslope):
    R_max = Fs * C / (2 * Kr)
    Fundamental FMCW range equation: the maximum beat frequency that can be
    represented is Fs/2, corresponding to a target at R_max.

get_range_resolution(ns, fs, fslope):
    δR = C / (ns * Kr / Fs) = C / B
    where B = ns*Kr/Fs is the effective chirp bandwidth. With windowing
    (is_adc_filtered=True) the resolution is not halved since the window
    broadens the main lobe by ~1.5-2x depending on window type.

get_velocity_resolution(nc, fstart, tc):
    δv = λ / (Tc * Nc) where λ = C/fstart
    Standard Doppler resolution: inversely proportional to the coherent
    processing interval (CPI = Tc * Nc).

fft_size(size):
    Returns the next power of 2 ≥ size for efficient FFT computation.

────────────────────────────────────────────────────────────────────────────────
CFAR DETECTION ALGORITHMS
────────────────────────────────────────────────────────────────────────────────
    NOTE: These CFAR functions are NOT used in the main RAEIVVmap() pipeline
    for generating training heatmaps. They are used in cache_test_cfar.py
    to generate CFAR point detections used as query helper points during
    generation model inference.

os_cfar(samples, ws, ngc, tos, order_statistic_fraction)
    1D Ordered Statistic CFAR detector.
    For each Cell Under Test (CUT) at index idx:
        - Collects ws/2 training cells before and after the CUT,
          excluding ngc guard cells adjacent to the CUT on each side.
          Guard cells prevent the target's own signal from contaminating
          the noise estimate.
        - Sorts training cells and takes the k-th value as noise estimate,
          where k = int(ws * order_statistic_fraction).
          OS-CFAR is more robust than CA-CFAR (Cell Averaging) in
          multi-target environments where nearby targets would inflate
          the noise estimate.
        - Declares detection if: samples[idx] > tcells[k] * tos
          tos (threshold over statistics) controls the false alarm rate.
    Returns binary detection mask.

nq_cfar_2d(samples, ws, ngc, quantile, tos)
    2D N-th Quantile CFAR detector operating on (range, azimuth) slices.
    Extends OS-CFAR to 2D by using a rectangular training region around
    each CUT, with guard cells in both dimensions. The noise estimate is
    the quantile-th quantile of all training cells collected from the
    four rectangular regions (above, below, left, right of the guard zone).
    Returns detection mask and list of ObjectDetected instances with
    (velocity_idx, range_idx, SNR) attributes.

mask_real_2d(cfar_power, radar_config, ws, ngc, quantile, tos)
    3D CFAR operating on the full (elevation, azimuth, Doppler, range) cube.
    For each (elevation, azimuth) slice:
        - Finds the Doppler bin with maximum power per range cell
        - Applies 2D CFAR in the (Doppler, range) plane around that bin
        - Records detection mask and physical Doppler velocity
    This is computationally expensive (O(Ne*Na*Nr*ws²)) and intended for
    offline processing only. Returns (mask, doppler_velocity) arrays of
    shape (Ne, Na, Nr).

ObjectDetected
    Simple data class storing the bin indices and SNR of a detected target:
        vidx: Doppler bin index
        ridx: range bin index
        aidx: azimuth bin index (set externally, not by CFAR)
        eidx: elevation bin index (set externally, not by CFAR)
        snr:  signal-to-noise ratio at detection

================================================================================
ADAPTATION NOTES FOR CUSTOM IWR1443 DEPLOYMENT
================================================================================
    virtual_array() and velocity_compensation() are hardware-agnostic and
    work with any MIMO configuration given correct txl/rxl antenna layouts.
    _get_bins() requires matching radar_config fields to your waveform:
        Fs, Kr, StartFrequency, chirpRampTime, adc_start_time, Ideltime,
        numTxChan, angles_DOA_az, angles_DOA_el, F_design
    All of these come from the .cfg file flashed to the radar — ensuring
    your waveform matches ColoRadar's 1843_coloradar.yml guarantees that
    the physical bin values and therefore the model's spatial calibration
    remain consistent with the training data distribution.
================================================================================
"""

"""Radar Digital Signal Processing.

This radar signal processing module provides the necessary tools to
process the raw IQ measurements of a MIMO radar sensor into exploitable
pointcloud and heatmap.

NOTE: Make sure that a calibration stage is applied to the raw ADC data
before further processing.
"""
import numpy as np


# Speed of light
C: float = 299792458.0
# Minimum number of szimuth bins
NUMBER_AZIMUTH_BINS_MIN: int = 32

# Minimum number of elevation bins
NUMBER_ELEVATION_BINS_MIN: int = 32

# Minimum number of doppler bins
NUMBER_DOPPLER_BINS_MIN: int = 16

# Minimum number of range bins
NUMBER_RANGE_BINS_MIN: int = 128



def steering_matrix(txl: np.array, rxl: np.array,
                            az: np.array, el: np.array,) -> np.array:
    """Build a steering matrix.

    Arguments:
        txl: TX Antenna layout
        rxl: RX Antenna layout
        az: Azimuth angle
        el: Elevation angle
    """
    taz = txl[:, 1]
    tel = txl[:, 2]
    raz = rxl[:, 1]
    rel = rxl[:, 2]

    laz = np.kron(taz, np.ones(len(raz))).reshape(-1, len(raz)) + raz
    laz = laz.reshape(-1, 1)
    lel = np.kron(tel, np.ones(len(rel))).reshape(-1, len(rel)) + rel
    lel = lel.reshape(-1, 1)
    # Virtual antenna array steering matrix
    smat = np.exp(
        1j * np.pi * (laz * (np.cos(az) * np.sin(el)) + lel * np.cos(el))
    )
    return smat

def virtual_array(adc_samples: np.array,
                  txl,
                  rxl) -> np.array:
    """Generate the virtual antenna array matching the layout provided.

    Arguments:
        adc_samples: Raw ADC samples with the shape (ntx, nrx, nc, ns)
                        ntx: Number of TX antenna
                        nrx: Number of RX antenna
                        nc: Number of chirps per frame
                        ns: Number of samples per chirp
        txl: TX antenna layout array
                - Structure per row: [tx_idx, azimuth, elevation]
                - Unit: Half a wavelength
        rxl: RX antenna layout array
                - Structure: [tx_idx, azimuth, elevation]
                - Unit: Half a wavelength

    Return:
        The virtual antenna array of shape (nel, naz, nc, ns)
            nel: Number of elevation layers
            naz: Number of azimuth positions
            nc, ns: See above (description of `adc_samples`)

        See the variable `va_shape` to see how the shape is estimated
    """
    _, _, nc, ns = adc_samples.shape

    # Shape of the virtual antenna array
    va_shape: tuple = (
        # Length of the elevation axis
        # the "+1" is to count for the 0-indexing used
        np.max(txl[:, 2]) + np.max(rxl[:, 2]) + 1,

        # Length of the azimuth axis
        # the "+1" is to count for the 0-indexing used
        np.max(txl[:, 1]) + np.max(rxl[:, 1]) + 1,

        # Number of chirps per frame
        nc,

        # Number of samples per chirp
        ns,
    )

    # Virtual antenna array
    va = np.zeros(va_shape, dtype=np.complex128)

    # *idx: index of the antenna element
    # *az: azimuth of the antenna element
    # *el: elevation of the antenna element
    for tidx, taz, tel in txl:
        for ridx, raz, rel in rxl:
            # When a given azimuth and elevation position is already
            # populated, the new value is added to the previous to have
            # a strong signal feedback
            # print(f'Adding contribution of TX{tidx}-RX{ridx} to virtual array position (az={taz+raz}, el={tel+rel})')
            va[tel+rel, taz+raz, :, :] += adc_samples[tidx, ridx, :, :]
    return va


def fft_size(size: int) -> int:
    """Computed the closest power of 2 to be use for FFT computation.

    Argument:
        size: current size of the samples.

    Return:
        Adequate window size for FFT.
    """
    return 2 ** int(np.ceil(np.log(size) / np.log(2)))


def get_max_range(fs: float, fslope: float) -> float:
    """Compute the maximum range of the radar.

    Arguments:
        fs: Sampling frequency
        fslope: Chirp slope frequency
    """
    return fs * C / (2 * fslope)

def _get_bins(ns, nc, na, ne, radar_config): 
    """Return the range, velocity, azimuth and elevation bins.
    Arguments:
        ne: Elevation FFT size
        na: Azimuth FFT size
        nc: Doppler FFT size
        ns: Range FFT size

    Return:
        range bins
        velocity bins
        azimuth bins
        elevation bins

    NOTE: The bins are returned in the order listed above
    """
    # Number of TX antenna
    ntx: int = radar_config.numTxChan

    # ADC sampling frequency
    fs: float = radar_config.Fs

    # Frequency slope
    fslope: float = radar_config.Kr

    # Start frequency
    fstart: float = radar_config.StartFrequency

    # Ramp end time
    te: float = radar_config.chirpRampTime + radar_config.adc_start_time

    # Chirp time
    tc: float = radar_config.Ideltime + te

    rbins = np.array([])        # Range bins
    vbins = np.array([])        # Doppler bins
    abins = np.array([])        # Azimuth bins
    ebins = np.array([])        # Elevation bins

    AZIMUTH_FOV = np.deg2rad(radar_config.angles_DOA_az[1] - radar_config.angles_DOA_az[0])
    ELEVATION_FOV = np.deg2rad(radar_config.angles_DOA_ele[1] - radar_config.angles_DOA_ele[0])

    # Antenna PCB design base frequency
    fdesign: float = radar_config.F_design
    d = 0.5 * ((fstart / 1e9 + (fslope / 1e9 * radar_config.numAdcSamples / fs) / 2) / fdesign)
    if ns:
        rbins = get_range_bins(ns, fs, fslope)

    if nc:
        # Velocity bins
        vbins = get_velocity_bins(ntx, nc, fstart, tc)

    if na:
        # Azimuth bins
        ares = 2 * AZIMUTH_FOV / na
        # Estimate azimuth angles and flip the azimuth axis
        abins = -1 * np.arcsin(
            np.arange(-AZIMUTH_FOV, AZIMUTH_FOV, ares) / (
                2 * np.pi * d
            )
        )

    if ne:
        # Elevation
        eres = 2 * ELEVATION_FOV / ne
        # Estimate elevation angles and flip the elevation axis
        ebins = -1 * np.arcsin(
            np.arange(-ELEVATION_FOV, ELEVATION_FOV, eres) / (
                2 * np.pi * d
            )
        )
    return rbins, vbins, abins, ebins


def get_max_velocity(ntx:int, fstart: float, tc: float) -> float:
    """Compute the maximum range of the radar.

    Arguments:
        ntx: Number of TX antenna
        fstart: Chirp start frequency
        tc: Chirp time
    """
    return (C / fstart) / (4.0 * tc * ntx)


def get_range_resolution(ns: int, fs: float, fslope,
                        is_adc_filtered: bool = True) -> float:
    """Compute the range resolution of a Radar sensor.

    Arguments:
        ns: Number of ADC samples per chirp
        fs: Sampling frequency
        fslope: Chrip frequency slope
        is_adc_filtered: Boolean flag to indicate if a window function
        has been applied to the ADC data before processing. In such case
        the range resolution is affected. This parameter is set to True
        by default.

    Return:
        Range resolution in meter
    """
    rres: float = C / (ns * fslope / fs)
    if not is_adc_filtered:
        rres = rres / 2
    return rres


def get_velocity_resolution(nc: int, fstart: float, tc: float,
                            is_adc_filtered: bool = True) -> float:
    """Compute the vlocity resolution of a Radar sensor.

    Arguments:
        nc: Number of chirps per frame
        fstart: Start frequency of the chirp
        tc: Chirp time
            tc = Idle time + End time
        is_adc_filtered: Boolean flag to indicate if a window function
            has been applied to the ADC data before processing. In such case
            the velocity resolution is affected. This parameter is set to True
            by default.

    Return:
        Range velocity resolutio n in meter/s
    """
    lbd: float = C / fstart # lambda
    vres = lbd / (tc * nc)
    if not is_adc_filtered:
        vres = vres / 2
    return vres



def get_range_bins(ns: int, fs: float, fslope) -> np.array:
    """Return the range bins.

    Arguments:
        ns: Number of ADC samples per chirp
        fs: Sampling frequency
        fslope: Chrip frequency slope

    Return:
        Array of range bins
    """
    rmax: float = get_max_range(fs, fslope)
    # Resolution used for rendering
    # Note: Not the actual sensor resolution
    rres = rmax / ns
    return np.arange(0, rmax, rres)


def get_velocity_bins(ntx: int, nv: int, fstart: float, tc: float) -> np.array:
    """Compute the velocity bins

    Arguments:
        ntx:ntx: Number of transmission antenna
        nv: Number of expected velocity bins
        fstart: Start frequency of the chirp
        tc: Chirp time
            tc = Idle time + End time

    Return:
        Array of velocity bins
    """
    vmax: float = get_max_velocity(ntx, fstart, tc)
    # Resolution used for rendering
    # Not the actual radar resolution
    vres = (2 * vmax) / nv

    bins = np.arange(-vmax, vmax, vres)
    return bins


def os_cfar(samples: np.array, ws: int, ngc: int = 2, tos: int = 8,order_statistic_fraction: float = 0.75) -> np.array:  
    """Ordered Statistic Constant False Alarm Rate detector.

    Arguments:
        samples: Non-Coherently integrated samples
        ws: Window Size
        ngc: Number of guard cells
        tos: Scaling factor

    Return:
        mask
    """
    ns: int = len(samples)
    k: int = int(ws * order_statistic_fraction)

    # Add leading and trailing zeros into order to run the algorithm over
    # the entire samples
    samples = np.append(np.zeros(ws), samples)
    samples = np.append(samples, np.zeros(ws))

    mask = np.zeros(ns)
    for idx in range(ns):
        # tcells: training cells
        pre_tcells = samples[ws + idx - ngc - (ws // 2) : ws + idx - ngc]
        post_tcells = samples[ws + idx + ngc + 1: ws + idx + ngc + (ws // 2) + 1]
        tcells = np.array([])
        tcells = np.append(tcells, pre_tcells)
        tcells = np.append(tcells, post_tcells)
        tcells = np.sort(tcells)
        if samples[ws + idx] > tcells[k] * tos:
            mask[idx] = 1
    return mask


class ObjectDetected:
    """Object detected.

    Definition of object detected by applying CFAR

    NOTE: It's possible to have multiple detections on the same object
    depending on the resolution of the radar sensor
    """

    vidx: int = -1      # Velocity bin index
    ridx: int = -1      # Range bin index
    aidx: int = -1      # Azimuth bin index
    eidx: int = -1      # Elevation bin
    snr: float = 0      # Signal over Noise ratio

    def __str__(self) -> str:
        return f"Obj(SNR:{self.snr:.2f})"

    def __repr__(self) -> str:
        return self.__str__()


def nq_cfar_2d(samples, ws: int, ngc: int,
             quantile: float = 0.75, tos: int = 8) -> np.array:
    """N'th quantile statistic Constant False Alarm Rate detector.

    The principle is exactly the same as the Ordered Statistic
    Constant False Alarm Rate detector. This routine just applies
    it on a 2D signal.

    Arguments:
        samples: 2D signal to filter
        ws (int): Window size
        ngc (int): Number of guard cells
        quantile (float): Order of the quantile to compute for the noise
            power estimation
        tos (int): Scaling factor for detection an object
    """
    nx, ny = samples.shape
    mask = np.zeros((nx, ny))
    detections: list[ObjectDetected] = []

    for xidx in range(nx):
        # s:start index  e:end index  b:before  a:after
        # Before CUT (Cell Under Test) start index on the x-axis
        xbs: int = xidx - ws 
        xbs = xbs if (xbs > 0) else 0 

        # Before CUT (Cell Under Test) end index on the x-axis
        xbe: int = xidx - ngc
        xbe = xbe if (xbe > 0) else 0

        # After CUT (Cell Under Test) start index on the x-axis
        xas: int = xidx + ngc + 1
        # After CUT (Cell Under Test) end index on the x-axis
        xae: int =  xidx + ws + 1
        xae = xae if (xae < nx) else nx

        for yidx in range(ny): 
            # Before CUT (Cell Under Test) start index on the y-axis
            ybs: int = yidx - ws
            ybs = ybs if (ybs > 0) else 0

            # Before CUT (Cell Under Test) end index on the y-axis
            ybe: int = yidx - ngc

            # After CUT (Cell Under Test) start index on the y-axis
            yas: int = yidx + ngc + 1

            # After CUT (Cell Under Test) end index on the y-axis
            yae: int =  yidx + ws + 1
            yae = yae if (yae < ny) else ny

            tcells = np.array([]) 
            if xbe > 0:
                tcells = samples[xbs:xbe, ybs:yae].reshape(-1)  

            if xas < nx - 1:
                tcells = np.append( 
                    tcells,
                    samples[xas:xae, ybs:yae].reshape(-1)
                )

            if ybe > 0:
                tcells = np.append(
                    tcells,
                    samples[xbe:xas, ybs:ybe,].reshape(-1)
                )

            if yas < nx - 1:
                tcells = np.append(
                    tcells,
                    samples[xbe:xas, yas:yae,].reshape(-1)
                )
            m = np.quantile(tcells, quantile, method="weibull") 
            if samples[xidx, yidx] > (m * tos):
                mask[xidx, yidx] = 1
                obj = ObjectDetected()
                obj.vidx = xidx
                obj.ridx = yidx
                obj.snr = samples[xidx, yidx] / m
                detections.append(obj)
    return mask, detections



def mask_real_2d(cfar_power, radar_config , ws: int, ngc: int,
             quantile: float = 0.75, tos: int = 2 ) -> np.array:
    ne, na, nv, nr = cfar_power.shape                                       # (elevation, azimuth, doppler, range)
    mask = np.zeros((ne, na, nr))                                           # (elevation, azimuth, range)
    dopplar_real = np.zeros((ne, na, nr))                                   # (elevation, azimuth, range)
    rbins, vbins, abins, ebins = _get_bins(nr, nv, na, ne, radar_config)
    doppler_max_indices = np.argmax(cfar_power, axis=2)                     #  (elevation, azimuth, range)
    for e in range(ne):
        for a in range(na):
            for r in range(nr):
                v = doppler_max_indices[e, a, r]
                # Before CUT (Cell Under Test) start index on the v-axis                
                vbs: int = v - ws  
                vbs = vbs if (vbs > 0) else 0  

                # Before CUT (Cell Under Test) end index on the v-axis
                vbe: int = v - ngc
                vbe = vbe if (vbe > 0) else 0

                # After CUT (Cell Under Test) start index on the v-axis
                vas: int = v + ngc + 1
                vas = vas if (vas < nv) else nv    

                # After CUT (Cell Under Test) end index on the v-axis
                vae: int = v + ws + 1
                vae = vae if (vae < nv) else nv    

                # Before CUT (Cell Under Test) start index on the r-axis
                rbs: int = r - ws
                rbs = rbs if (rbs > 0) else 0  

                # Before CUT (Cell Under Test) end index on the r-axis
                rbe: int = r - ngc
                rbe = rbe if (rbe > 0) else 0  

                # After CUT (Cell Under Test) start index on the r-axis
                ras: int = r + ngc + 1
                ras = ras if (ras < nr) else nr

                # After CUT (Cell Under Test) end index on the r-axis
                rae: int = r + ws + 1
                rae = rae if (rae < nr) else nr

                tcells = np.array([]) 

                # Before doppler dimension area of CUT
                if vbe > 0:
                    tcells = cfar_power[e, a, vbs:vbe, rbs:rae].reshape(-1)

                # After doppler dimension area of CUT
                if vas < nv - 1:  
                    tcells = np.append(
                        tcells,
                        cfar_power[e, a, vas:vae, rbs:rae].reshape(-1)
                    )

                # Before range dimension area of CUT
                if rbe > 0:
                    tcells = np.append(
                        tcells,
                        cfar_power[e, a, vbe:vas, rbs:rbe].reshape(-1)
                    )

                # After range dimension area of CUT
                if ras < nr - 1:
                    tcells = np.append(
                        tcells,
                        cfar_power[e, a, vbe:vas, ras:rae].reshape(-1)
                    )         
                m = np.quantile(tcells, quantile, method="weibull") 
                if cfar_power[e, a, v, r] > (m * tos):
                    mask[e, a ,r] = 1
                    dopplar_real[e, a ,r] = vbins[v]
                else:
                    mask[e, a ,r] = 0
                    dopplar_real[e, a ,r] = 0
    return mask, dopplar_real


def velocity_compensation( ntx, nc) -> None:
    """Generate the compensation matrix for velocity-induced phase-shift.

    Meant to compensate the velocity-induced phase shift created by TDM MIMO
    configuration.

    Arguments:
        ntx: Number of transmission antenna
        nc: Number of chirps per frame

    Return:
        Phase shift correction matrix
    """
    tl = np.arange(0, ntx)
    cl = np.arange(-nc//2, nc//2)
    tcl = np.kron(tl, cl) / (ntx * nc)
    # Velocity compensation
    vcomp = np.exp(-2j * np.pi * tcl)
    vcomp = vcomp.reshape(ntx, 1, nc, 1)
    return vcomp
