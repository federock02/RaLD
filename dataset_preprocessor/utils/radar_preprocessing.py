'''
================================================================================
RADAR SIGNAL PROCESSING — dataset_preprocessor/utils/radar_preprocessing.py
================================================================================

PURPOSE:
    Implements the full FMCW radar signal processing chain that converts raw
    complex ADC samples from the IWR1443 single-chip radar into a 3-channel
    Range-Azimuth-Elevation (RAE) heatmap tensor. This is the core DSP module
    of the preprocessing pipeline, called by radar.py for every frame.

CONSTANT:
    NOISE_THRESHOLD = 0.30
    The 30th percentile of the power cube is used as the noise floor estimate
    for normalization. Values below this threshold are considered noise.

================================================================================
RAEIVVmap — SIGNAL PROCESSING PIPELINE
================================================================================

INPUT:
    radar_adc_data: (Ntx, Nrx, Nc, Ns) complex128
        Ntx = number of TX antennas (3 for IWR1443)
        Nrx = number of RX antennas (4 for IWR1443)
        Nc  = number of chirps per frame
        Ns  = number of ADC samples per chirp
    radar_config: EasyDict with waveform and FFT size parameters
    tx_array: (Ntx, 2) int — TX antenna positions in half-wavelength grid units
    rx_array: (Nrx, 2) int — RX antenna positions in half-wavelength grid units

OUTPUT:
    RAEmap: (Nr, Na, Ne, 3) float32
        Nr = range bins (range_fftsize after cropping)
        Na = azimuth bins (ANGLE_fftsize)
        Ne = elevation bins (ELEVATION_fftsize)
        Channel 0: intensity (noise-normalized log power, dB)
        Channel 1: dominant Doppler velocity (m/s)
        Channel 2: validity mask (binary float)

================================================================================
PIPELINE — ORDER OF OPERATIONS
================================================================================

STEP 1 — RANGE FFT
    A Blackman window w(n) is applied elementwise along the sample axis (axis=-1)
    before the FFT:
        w(n) = 0.42 - 0.5*cos(2πn/N) + 0.08*cos(4πn/N)
    The Blackman window provides -58dB peak sidelobe level, significantly better
    than a rectangular window (-13dB), at the cost of a slightly wider main lobe
    (~1.7x). This suppresses spectral leakage from strong nearby reflectors that
    would otherwise mask weaker targets at adjacent range bins.

    FFT is computed along axis=-1 (sample dimension) with zero-padding to
    radar_config.range_fftsize (typically larger than Ns for interpolation):
        rfft[Ntx, Nrx, Nc, range_fftsize] = FFT(adc * window, range_fftsize)
    Output is complex. Each bin k corresponds to a beat frequency f_beat = k*Fs/range_fftsize,
    which maps to range: R = (c * f_beat) / (2 * Kr) where Kr is the frequency slope.

STEP 2 — DOPPLER FFT AND VELOCITY COMPENSATION
    FFT along chirp axis (axis=-2) with zero-padding to doppler_fftsize:
        dfft[Ntx, Nrx, doppler_fftsize, range_fftsize] = FFT(rfft, doppler_fftsize, axis=-2)
    fftshift along axis=-2 centers zero-velocity at the middle of the Doppler axis,
    so negative velocities (approaching) are on the left and positive (receding) right.

    velocity_compensation(ntx, doppler_fftsize) computes a phase correction matrix
    to undo the Doppler ambiguity introduced by TDM-MIMO (Time Division Multiplexing
    MIMO). In TDM-MIMO, TX antennas fire sequentially one chirp at a time rather
    than simultaneously. This means TX_i's contribution spans chirps [i, i+Ntx,
    i+2*Ntx, ...], introducing a phase progression of exp(j*2π*i/Ntx) per Doppler
    bin relative to TX_0. The compensation multiplies each TX channel by the inverse
    phase ramp to restore a common Doppler reference across all virtual antennas,
    which is required for coherent beamforming in the next step.

STEP 3 — VIRTUAL ARRAY SYNTHESIS
    virtual_array(dfft, tx_array, rx_array) constructs the virtual aperture by
    placing each (TX_i, RX_j) channel at its virtual phase center position:
        virtual_pos(i,j) = tx_array[i] + rx_array[j]
    For IWR1443 (3 TX, 4 RX): 12 virtual elements are created. Their positions
    in the half-wavelength grid determine the 2D spatial frequency content.
    The virtual array is arranged to provide both azimuth (horizontal) and
    elevation (vertical) angular resolution — the 3 TX are stacked vertically
    and 4 RX horizontally, creating an L-shaped virtual aperture.
    Output shape: (Nvirtual, doppler_fftsize, range_fftsize)
    where Nvirtual = Ntx * Nrx = 12, ordered by virtual position.

STEP 4 — AZIMUTH FFT (BEAMFORMING)
    FFT along virtual array axis (axis=1) with zero-padding to ANGLE_fftsize:
        afft[ANGLE_fftsize, doppler_fftsize, range_fftsize] = FFT(_dfft, ANGLE_fftsize, axis=1)
    fftshift centers broadside (0°) at the middle of the azimuth axis.
    This is a DFT beamformer — equivalent to evaluating the array steering vector
    response at ANGLE_fftsize uniformly spaced spatial frequencies sin(θ).
    Azimuth resolution ≈ λ / (Nvirtual_az * d) where d is element spacing.

STEP 5 — ELEVATION FFT (BEAMFORMING)
    FFT along elevation axis (axis=0) with zero-padding to ELEVATION_fftsize:
        efft[ELEVATION_fftsize, ANGLE_fftsize, doppler_fftsize, range_fftsize]
    fftshift centers 0° elevation at the middle.
    After these two spatial FFTs the tensor is a full 4D radar data cube in
    (elevation, azimuth, Doppler, range) space — every cell represents the
    complex response at a specific (el, az, velocity, range) combination.

STEP 6 — RANGE CROPPING
    Near-range bins [0 : range_fftsize * crop_low] are zeroed to remove
    TX-RX antenna coupling artifacts (self-interference at range ≈ 0).
    Far-range bins [-range_fftsize * crop_high :] are zeroed to remove
    noise floor beyond the unambiguous range determined by the waveform.
    crop_low and crop_high are fractional parameters from radar_config.

STEP 7 — POWER SPECTRUM AND VELOCITY EXTRACTION
    Power cube: FFT_power = |efft|² shape (Ne, Na, Nv, Nr)

    Dominant velocity per voxel:
        max_indices = argmax(FFT_power, axis=2)   → (Ne, Na, Nr)
        max_velocity = vbins[max_indices]          → (Ne, Na, Nr)
    vbins is the physical velocity axis in m/s computed by radardsp._get_bins()
    using the waveform parameters. The result is transposed to (Nr, Na, Ne).

    Validity mask:
        sorted along Doppler axis, then:
        valid = sorted[:,:,-1] * (1 - 0.30) > sorted[:,:,-2]
    A voxel is valid if its peak Doppler bin power is more than 70% larger than
    the second-highest bin. This identifies clean single-target responses and
    rejects diffuse clutter, multipath, and noise where power is spread across
    multiple Doppler bins. Result transposed to (Nr, Na, Ne).

STEP 8 — DOPPLER INTEGRATION AND NOISE NORMALIZATION
    Doppler axis is collapsed by summation:
        FFT_power = sum(FFT_power, axis=-2)   → (Ne, Na, Nr)
    This integrates all velocity components into a single intensity value per
    spatial voxel, making the heatmap velocity-agnostic for the intensity channel.

    Noise floor estimation:
        noise = quantile(FFT_power, 0.30)   scalar
    The 30th percentile of the entire cube is taken as the noise floor — the
    assumption is that at least 30% of voxels contain only noise. Dividing by
    this value normalizes the dynamic range and makes the output scene-independent.
    A small epsilon (1e-6) prevents division by zero.

STEP 9 — LOGARITHMIC COMPRESSION AND OUTPUT STACKING
    dB conversion:
        dpcl = 10 * log10(FFT_power / noise + 1)
    The +1 prevents log(0) for zero-power voxels. The result is a log-compressed
    noise-normalized intensity map transposed to (Nr, Na, Ne).

    Final output stacks the three channels along a new last axis:
        result = stack([intensity, velocity, validity], axis=-1)
              → (Nr, Na, Ne, 3) float32

    This 3-channel tensor is what the RaLD generation model conditions on —
    channel 0 (intensity) is the primary conditioning signal used by the radar
    encoder in EDMPrecond.process_radar_cond(), while channels 1 and 2 provide
    supplementary motion and confidence information.

================================================================================
ADAPTATION NOTES FOR CUSTOM IWR1443 DEPLOYMENT
================================================================================
    To use this pipeline with your own IWR1443:
    1. Match the waveform config (range_fftsize, doppler_fftsize, ANGLE_fftsize,
       ELEVATION_fftsize, crop_low, crop_high, Kr, Fs, SamplePerChripUp) exactly
       to ColoRadar's 1843_coloradar.yml by flashing the same .cfg to your radar.
    2. Provide the correct antenna_array.txt matching your board's TX/RX layout.
    3. NOISE_THRESHOLD=0.30 may need tuning for different environments — indoor
       environments with many reflectors will have a higher noise floor than
       outdoor open spaces.
================================================================================
'''

import numpy as np
import dataset_preprocessor.utils.radardsp as radardsp
import time
import matplotlib.pyplot as plt


NOISE_THRESHOLD = 0.30  # 30th percentile

def RAEIVVmap(radar_adc_data,radar_config, tx_array, rx_array):
    ''' 
        @Author: WSP
        Args:
            radar_adc_data: (ntx, nrx, nc, ns)
            radar_config: radar configuration
            tx_array: (ntx, 3)
            rx_array: (nrx, 3)
        Returns:
            RAEmap: (range, azimuth, elevation, 3)
                0: intensity
                1: velocity
                2: validity
    '''
    # print("\n--------------------------------------------------------------------\n")
    # print(f'RAEIVVmap: Processing radar frame with shape {radar_adc_data.shape}')
    ntx, nrx, nc, ns = radar_adc_data.shape

    radar_adc_data *= np.blackman(ns).reshape(1, 1, 1, -1)
    # print(f'Applied Blackman window to ADC data. Shape after windowing: {radar_adc_data.shape}')

    rfft = np.fft.fft(radar_adc_data, radar_config.range_fftsize, -1)
    # print(f'Computed Range FFT. Shape after RFFT: {rfft.shape}')
    # # Visualization for debugging
    # plt.imshow(20*np.log10(np.abs(rfft[0,0,:,:])+1e-6), aspect='auto', origin='lower')
    # plt.title('Range FFT Magnitude (dB) for TX0-RX0')
    # plt.xlabel('Range Bin')
    # plt.ylabel('Chirp')
    # plt.colorbar(label='Magnitude (dB)')
    # plt.show()

    dfft = np.fft.fft(rfft, radar_config.doppler_fftsize, -2)
    # print(f'Computed Doppler FFT. Shape after DFFT: {dfft.shape}')
    dfft = np.fft.fftshift(dfft, -2)
    # print(f'Applied FFT shift to center zero velocity. Shape after shift: {dfft.shape}')
    vcomp = radardsp.velocity_compensation(ntx, radar_config.doppler_fftsize)
    # print(f'Computed velocity compensation. Shape: {vcomp.shape}')
    dfft *= vcomp
    # print(f'Applied velocity compensation. Shape after compensation: {dfft.shape}')
    # # Visualization for debugging
    # plt.imshow(20*np.log10(np.abs(dfft[0,0,:,:])+1e-6), aspect='auto', origin='lower')
    # plt.title('Doppler FFT Magnitude (dB) for TX0-RX0 after Velocity Compensation')
    # plt.xlabel('Range Bin')
    # plt.ylabel('Doppler Bin')
    # plt.colorbar(label='Magnitude (dB)')
    # plt.show()
    
    # print(f'Performing virtual array synthesis with TX array\n{tx_array}\nand RX array\n{rx_array}')
    _dfft = radardsp.virtual_array(dfft, tx_array, rx_array) 
    # print(f'Constructed virtual array. Shape after virtual array synthesis: {_dfft.shape}')
    # print(f"Element [1,0,0,:] of virtual array data (before spatial FFTs): {np.array(_dfft[1,0,0,:]).mean():.2f} ± {np.array(_dfft[1,0,0,:]).std():.2f} (complex mean and std)")
    # print(_dfft[1,0,0,:])

    afft = np.fft.fft(_dfft, radar_config.ANGLE_fftsize, 1) 
    # print(f'Computed Azimuth FFT. Shape after AFFT: {afft.shape}')
    # Spectral shift
    afft = np.fft.fftshift(afft, 1)
    # print(f'Applied FFT shift to center broadside. Shape after shift: {afft.shape}')


    efft = np.fft.fft(afft, radar_config.ELEVATION_fftsize, 0)
    # print(f'Computed Elevation FFT. Shape after EFFT: {efft.shape}')
    efft = np.fft.fftshift(efft, 0)
    # print(f'Applied FFT shift to center elevation. Shape after shift: {efft.shape}')


    # Set the values of the head and tail parts to 0
    efft[:, :, :, 0:int(efft.shape[-1] * radar_config.crop_low)] = 0    
    efft[:, :, :, -int(efft.shape[-1] * radar_config.crop_high):] = 0
    # print(f'Applied range cropping. Shape after cropping: {efft.shape}')
    # print(efft[:, :, 0, 0])  # print the first element of the cropped FFT for debugging
    ne, na, nv, nr = efft.shape  
    _, vbins, _, _ = radardsp._get_bins(nv, nr, na, ne, radar_config)
    # print(f'Computed velocity bins. Shape: {vbins.shape}')
    FFT_power = np.abs(efft) ** 2                                                         # (elevation, azimuth, doppler, range)
    # print(f'Computed power cube. Shape: {FFT_power.shape}')

    max_indices = np.argmax(FFT_power, axis=2)                                            # (elevation, azimuth, range)
    # print(f'Computed max Doppler indices. Shape: {max_indices.shape}')
    max_velocity = vbins[max_indices]                                                     # (elevation, azimuth, range)
    # print(f'Mapped max indices to velocities. Shape: {max_velocity.shape}')
    max_velocity = np.transpose(max_velocity, (2, 1, 0))                                  # (range,azimuth,elevation) Velocity
    # print(f'Extracted max velocity per voxel. Shape after transpose: {max_velocity.shape}')
    sorted_values = np.sort(FFT_power, axis=2)
    # print(f'Sorted power values along Doppler axis. Shape: {sorted_values.shape}')
    valid_mask = sorted_values[:, :, -1] * (1-NOISE_THRESHOLD) > sorted_values[:, :, -2]
    # print(f'Computed validity mask. Shape: {valid_mask.shape}')
    valid_mask = np.transpose(valid_mask, (2, 1, 0))                                      # (range,azimuth,elevation) Mask
    # print(f'Transposed validity mask. Shape after transpose: {valid_mask.shape}')
    FFT_power = np.sum(FFT_power, axis=-2)                                                # (elevation, azimuth, range)
    # print(f'Collapsed Doppler axis by summation. Shape after summation: {FFT_power.shape}')
    noise = np.quantile(FFT_power, NOISE_THRESHOLD, (0,1,2))                              # (elevation, azimuth)
    # print(f'Estimated noise floor using quantile. Shape: {noise.shape}, Value: {noise}')
    FFT_power /= (noise+1e-6)
    # print(f'Normalized power cube. Shape: {FFT_power.shape}')
    # Convert to dB
    dpcl = 10 * np.log10(FFT_power + 1)
    # print(f'Converted power to dB scale. Shape: {dpcl.shape}')
    dpcl_trans = np.transpose(dpcl, (2, 1, 0))                                            # (range,azimuth,elevation) Intensity
    # print(f'Transposed intensity map. Shape after transpose: {dpcl_trans.shape}')
    # concat intensity, velocity, validity
    result = np.stack((dpcl_trans, max_velocity, valid_mask), axis=-1, dtype=np.float32)  # (range,azimuth,elevation,3)
    # print(f'Final RAEIVVmap shape: {result.shape}')
    # Visualization for debugging
    # plt.figure(figsize=(18, 10))
    # plt.subplot(2, 3, 1)
    # plt.imshow(result[:, :, 0, 0], aspect='auto', origin='lower', vmin=-2.5, vmax=45)
    # plt.title('Range-Azimuth Heatmap (Elevation slice 0)')
    # plt.xlabel('Azimuth Bin')
    # plt.ylabel('Range Bin')
    # plt.colorbar(label='Intensity (dB)')
    # plt.subplot(2, 3, 2)
    # plt.imshow(result[:, :, 0, 1], aspect='auto', origin='lower')
    # plt.title('Dominant Velocity (Elevation slice 0)')
    # plt.xlabel('Azimuth Bin')
    # plt.ylabel('Range Bin')
    # plt.colorbar(label='Velocity (m/s)')
    # plt.subplot(2, 3, 3)
    # plt.imshow(result[:, :, 0, 2], aspect='auto', origin='lower')
    # plt.title('Validity Mask (Elevation slice 0)')
    # plt.xlabel('Azimuth Bin')
    # plt.ylabel('Range Bin')
    # plt.colorbar(label='Validity (binary)')
    # plt.subplot(2, 3, 4)
    # plt.imshow(result[:, :, 1, 0], aspect='auto', origin='lower', vmin=-2.5, vmax=45)
    # plt.title('Range-Azimuth Heatmap (Elevation slice 1)')
    # plt.xlabel('Azimuth Bin')
    # plt.ylabel('Range Bin')
    # plt.colorbar(label='Intensity (dB)')
    # plt.subplot(2, 3, 5)
    # plt.imshow(result[:, :, 1, 1], aspect='auto', origin='lower')
    # plt.title('Dominant Velocity (Elevation slice 1)')
    # plt.xlabel('Azimuth Bin')
    # plt.ylabel('Range Bin')
    # plt.colorbar(label='Velocity (m/s)')
    # plt.subplot(2, 3, 6)
    # plt.imshow(result[:, :, 1, 2], aspect='auto', origin='lower')
    # plt.title('Validity Mask (Elevation slice 1)')
    # plt.xlabel('Azimuth Bin')
    # plt.ylabel('Range Bin')
    # plt.colorbar(label='Validity (binary)')
    # plt.tight_layout()
    # plt.show()

    time.sleep(0.1)  # Just to make sure all print statements are flushed before returning
    return result