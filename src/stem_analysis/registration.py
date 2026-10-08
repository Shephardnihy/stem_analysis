import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks
from skimage.filters import window, sobel
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.signal import find_peaks
from skimage.transform import warp_polar

from itertools import permutations

def real_cross_correlation(img1, img2):
    """
    Compute the real-space cross-correlation of two 2D images using FFT method.

    Parameters
    ----------
    img1 : np.ndarray
        First 2D image.
    img2 : np.ndarray
        Second 2D image.

    Returns
    -------
    np.ndarray
        Cross-correlation of the two images.
    """

    f1 = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img1)))
    f2 = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img2)))
    C = (f2 * np.conj(f1))
    return np.abs(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(C))))


def phase_cross_correlation(img1, img2):
    """
    Compute the phase cross-correlation of two 2D images.

    Parameters
    ----------
    img1 : np.ndarray
        First 2D image.
    img2 : np.ndarray
        Second 2D image.

    Returns
    -------
    np.ndarray
        Phase cross-correlation of the two images.
    """

    f1 = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img1))) # centered fft of img1
    f2 = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img2))) # centered fft of img2
    C = f2 * np.conj(f1) # cross-power spectrum
    phase = np.angle(C/np.abs(C)) # phase of the cross-power spectrum
    return phase

def estimate_shift(img1, img2, method = 'phase', max_shift = None):
    """
    Estimate the shift between two 2D images using cross-correlation or phase cross-correlation .

        Parameters
        ----------
        img1 : np.ndarray
            First 2D image.
        img2 : np.ndarray
            Second 2D image.

        method : str, optional
            Method to use for shift estimation. Options are 'phase' for phase cross-correlation
            and 'real' for standard cross-correlation. 
            
            'phase' estimates shift by fitting the phase shift between two images in the Fourier domain,
            more suitable for morphology-type micrographs.
            'real' estimates shift by finding the peak of the standard cross-correlation between the two images,
            more suitable for images with distinct features or crystal structures.

        max_shift : tuple of int, optional
            Maximum allowed shift in (dx, dy). If None, no limit is applied.

        Returns
        -------
        np.ndarray
            Relative shift (dx, dy) between the two images.
    """
    # Check the shift convention
    # Phase_cross_correlation checked
    # Real_cross_correlation not checked

    nrow, ncol = img1.shape

    krow = np.fft.fftshift(np.fft.fftfreq(nrow))
    kcol = np.fft.fftshift(np.fft.fftfreq(ncol))
    Krow, Kcol = np.meshgrid(krow, kcol, indexing='ij')

    rx, ry = np.arange(nrow)- nrow/2, np.arange(ncol)- ncol/2
    rX, rY = np.meshgrid(rx, ry, indexing='ij')

    if max_shift is not None:
        # Convert maximum shift in pixels to maximum frequency in the Fourier domain.
        drow_max = max_shift[0]
        dcol_max = max_shift[1]
        krow_max = 1 / (2 * drow_max)
        kcol_max = 1 / (2 * dcol_max)
        mask_k = np.sqrt((Krow/krow_max)**2 + (Kcol/kcol_max)**2) < 1
        mask_r = np.sqrt((rX/drow_max)**2 + (rY/dcol_max)**2) < 1
    else:
        mask_k = np.ones_like(Krow, dtype=bool)
        mask_r = np.ones_like(rX, dtype=bool)
    
    if method == 'phase':
        phase = phase_cross_correlation(img1, img2)
        A = np.column_stack([
                Krow[mask_k],
                Kcol[mask_k],
                np.ones(np.sum(mask_k))
        ])
        
        b = phase[mask_k]
        # Solve the least squares problem to estimate the shift in the Fourier domain
        coef, *_ = np.linalg.lstsq(A, b.ravel(), rcond=None)
    
        drow = coef[0] / (2*np.pi)
        dcol = coef[1] / (2*np.pi)

    elif method == 'real':
        cc = real_cross_correlation(img1, img2)
        max_idx = np.unravel_index(np.argmax(cc*mask_r), cc.shape)
        drow = max_idx[0] - nrow//2
        dcol = max_idx[1] - ncol//2
    
    return drow, dcol


def pairwise_shifts(stack, max_shift = None, method='phase', output = True):
    """
    Returns shifts for every frame pair using the `estimate_shift` function.

    Parameters
    ----------
    stack : np.ndarray
        3D array of shape (Nframe, sx, sy) containing the image stack.
    max_shift : tuple of int, optional
        Maximum allowed shift (dx, dy) for the `estimate_shift` function.
    method : {'phase', 'real'}, optional
        Method to use for estimating shifts. 'phase' uses phase cross-correlation,
        'real' uses standard cross-correlation.
    
    Returns
    -------
    np.ndarray
        Array of shape (Nframe, Nframe, 2) containing the estimated shifts (drow, dcol) for each frame pair.

    Each result row is:
      [reference_frame, moving_frame, drow, dcol]

    (drow, dcol) is the translation to apply to `moving_frame`
    to align it with `reference_frame`.
    """
    stack = np.asarray(stack, dtype=np.float32)

    if stack.ndim != 3:
        raise ValueError("Expected stack with shape (Nframe, sx, sy)")

    results = np.zeros((stack.shape[0], stack.shape[0], 2), dtype=float)

    for reference_idx, moving_idx in permutations(range(stack.shape[0]), 2):
        if output:
            print(f"Estimating shift between frame {reference_idx} and frame {moving_idx}")
        shift = estimate_shift(stack[reference_idx], stack[moving_idx], max_shift=max_shift, method=method)

        drow, dcol = shift
        results[reference_idx, moving_idx] = (drow, dcol)

    return results

def fit_transitive_shift_matrix(measured_shift_matrix, valid=None):
    """Fit the closest shift matrix satisfying Eq. (3).

    The fitted matrix has the form R[i, j] = position[i] - position[j],
    so R[i, k] == R[i, j] + R[j, k] for every i, j, and k.

    Parameters
    ----------
    measured_shift_matrix : ndarray, shape (Nframe, Nframe, 2)
        Measured (row, column) shifts.  R[i, j] must be the shift to
        apply to frame j to align it with frame i.
    valid : ndarray of bool, shape (Nframe, Nframe), optional
        Registrations to include in the fit.  This can exclude outliers.

    Returns
    -------
    fitted_shift_matrix : ndarray, shape (Nframe, Nframe, 2)
    frame_positions : ndarray, shape (Nframe, 2)
        Positions relative to frame 0.
    residuals : ndarray, shape (Nframe, Nframe, 2)
        Measured minus fitted shifts; excluded entries are NaN.
    """

    # Needs further revision, figure out what exactly did.
    measured = np.asarray(measured_shift_matrix, dtype=float)
    if measured.ndim != 3 or measured.shape[0] != measured.shape[1] or measured.shape[2] != 2:
        raise ValueError("Expected shape (Nframe, Nframe, 2)")

    n_frames = measured.shape[0]
    finite = np.all(np.isfinite(measured), axis=-1)
    off_diagonal = ~np.eye(n_frames, dtype=bool)
    valid = finite & off_diagonal if valid is None else (np.asarray(valid, dtype=bool) & finite & off_diagonal)

    i, j = np.nonzero(valid)
    if len(i) < n_frames - 1:
        raise ValueError("Not enough valid pairwise registrations to connect all frames")

    # Each row imposes position[i] - position[j] = measured[i, j].
    design = np.zeros((len(i) + 1, n_frames), dtype=float)
    design[np.arange(len(i)), i] = 1
    design[np.arange(len(i)), j] = -1
    design[-1, 0] = 1  # Fix the otherwise arbitrary origin: position[0] = 0.

    rhs = np.vstack((measured[i, j], np.zeros(2)))
    frame_positions, _, rank, _ = np.linalg.lstsq(design, rhs, rcond=None)
    if rank < n_frames:
        raise ValueError("Valid registrations do not connect every frame")

    fitted = frame_positions[:, None, :] - frame_positions[None, :, :]
    residuals = measured - fitted
    residuals[~valid] = np.nan
    np.fill_diagonal(residuals[..., 0], 0.0)
    np.fill_diagonal(residuals[..., 1], 0.0)
    return fitted, frame_positions, residuals


import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks


def phase_correlation_candidates(
    image1,
    image2,
    n_peaks=10,
    min_distance=5,
    subpixel=False,
):
    """
    Find candidate translations between two images using
    Fourier phase correlation, followed by real-space
    correlation evaluation.

    Parameters
    ----------
    image1, image2 : 2D ndarray
        Images to register. Must have the same shape.

    n_peaks : int
        Number of strongest phase-correlation peaks to consider.

    min_distance : int
        Minimum separation between detected peaks.

    subpixel : bool
        If True, refine the best peak using a quadratic fit.

    Returns
    -------
    best_shift : tuple
        (dy, dx) shift to apply to image2 to align it with image1.

    candidates : list of dict
        All tested candidate translations, sorted by CCF.
    """
    # Needs additional improvement to handle images with different pixel dimensions.
    image1 = np.asarray(image1, dtype=float)
    image2 = np.asarray(image2, dtype=float)

    if image1.shape != image2.shape:
        raise ValueError("Images must have the same shape.")

    H, W = image1.shape

    # ------------------------------------------------------------
    # 1. Fourier phase correlation
    # ------------------------------------------------------------

    f1 = np.fft.fft2(image1)
    f2 = np.fft.fft2(image2)

    cross_power = f1 * np.conj(f2)

    denominator = np.abs(cross_power)
    denominator[denominator == 0] = 1

    cross_power /= denominator

    corr = np.fft.ifft2(cross_power).real

    # Shift zero displacement to center for peak finding
    corr_shifted = np.fft.fftshift(corr)

    # ------------------------------------------------------------
    # 2. Find strongest local maxima
    # ------------------------------------------------------------

    # Maximum-filter based local maxima
    local_max = corr_shifted == ndimage.maximum_filter(
        corr_shifted,
        size=2 * min_distance + 1
    )

    peak_y, peak_x = np.nonzero(local_max)

    peak_values = corr_shifted[peak_y, peak_x]

    # Sort strongest first
    order = np.argsort(peak_values)[::-1]

    peak_y = peak_y[order[:n_peaks]]
    peak_x = peak_x[order[:n_peaks]]
    peak_values = peak_values[order[:n_peaks]]

    # Convert fftshifted coordinates back to FFT coordinates
    peak_y_fft = (peak_y - H // 2) % H
    peak_x_fft = (peak_x - W // 2) % W

    # ------------------------------------------------------------
    # 3. Generate four periodic interpretations
    # ------------------------------------------------------------

    candidates = []

    for py, px, peak_value in zip(
        peak_y_fft,
        peak_x_fft,
        peak_values
    ):

        # Four possible interpretations of the periodic FFT peak
        possible_shifts = [
            (py, px),
            (py - H, px),
            (py, px - W),
            (py - H, px - W),
        ]

        for dy, dx in possible_shifts:

            # ----------------------------------------------------
            # 4. Evaluate real-space overlap
            # ----------------------------------------------------

            y1_start = max(0, dy)
            y1_end   = min(H, H + dy)

            y2_start = max(0, -dy)
            y2_end   = min(H, H - dy)

            x1_start = max(0, dx)
            x1_end   = min(W, W + dx)

            x2_start = max(0, -dx)
            x2_end   = min(W, W - dx)

            if y1_end <= y1_start or x1_end <= x1_start:
                continue

            a = image1[
                y1_start:y1_end,
                x1_start:x1_end
            ]

            b = image2[
                y2_start:y2_end,
                x2_start:x2_end
            ]

            # Normalized cross correlation
            a0 = a - np.mean(a)
            b0 = b - np.mean(b)

            denom = np.sqrt(
                np.sum(a0**2) *
                np.sum(b0**2)
            )

            if denom == 0:
                ccf = -np.inf
            else:
                ccf = np.sum(a0 * b0) / denom

            candidates.append({
                "dy": dy,
                "dx": dx,
                "phase_peak": peak_value,
                "ccf": ccf,
            })

    # ------------------------------------------------------------
    # 5. Sort by real-space correlation
    # ------------------------------------------------------------

    candidates.sort(
        key=lambda x: x["ccf"],
        reverse=True
    )

    best = candidates[0]

    best_shift = (
        best["dy"],
        best["dx"]
    )

    return best_shift, candidates

