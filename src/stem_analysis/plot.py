import matplotlib.pyplot as plt
import numpy as np
import colorcet as cc
from matplotlib_scalebar.scalebar import ScaleBar
from matplotlib.widgets import Button, Slider, RangeSlider
from skimage.filters import window
from pathlib import Path

NATURE_STYLE = str(Path(__file__).with_name("nature.mplstyle"))


# Active
def PlotImage(fig, image, dr, norm = 'linear', cmap = 'gray', vmin= None,  vmax = None, interpolation = 'none', unit = 'nm', dimension = 'real-space', sbar_length = None,
              sbar_orientation = 'auto', sbar_space = 0.1, sbar_pad = 0.015, sbar_height = 0.015, fontsize = None, show = True):
    """
    Plotting 2D image with scalebar

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure object to plot the image on.
    image : np.ndarray
        2D array representing the image to be plotted.
    dr : float
        Pixel size in the specified unit.
    norm : str or Normalize, optional
        Normalization to use for the image. Default is 'linear'.
        Normalization is the same as in matplotlib's `imshow` function.
    cmap : str, optional
        Colormap to use for the image. Default is 'gray'.
    interpolation : str or bool, optional
        Interpolation method to use for the image. Default is False (no interpolation).
    vmin : float, optional
        Minimum value for colormap scaling. Default is None.
        If None, the minimum value of the image will be used.
    vmax : float, optional
        Maximum value for colormap scaling. Default is None.
        If None, the maximum value of the image will be used.
    unit : str, optional
        Unit of length for the scalebar. Default is 'nm'.
    dimension : str, optional
        'real-space' or 'reciprocal-space'. Determines the scalebar labeling. Default is 'real-space'.
    
    sbar_length : float, optional
        Scalebar length in `unit`. Default is None, which picks a "nice"
        value (1, 2 or 5 x 10^n) close to 25% of the image side the bar runs along.
    sbar_orientation : {'auto', 'horizontal', 'vertical'}, optional
        'horizontal' puts the bar below the image (right-aligned);
        'vertical' puts it to the right of the image (bottom-aligned).
        'auto' (default) runs the bar along the image's long side:
        vertical if the image is taller than wide, otherwise horizontal.
    sbar_space : float, optional
        Fraction of the figure reserved for the scalebar and its label:
        figure height below the image (horizontal) or figure width to its
        right (vertical). Default is 0.1.
    sbar_pad : float, optional
        Gap between the image and the scalebar, as a fraction of the figure
        height (horizontal) or width (vertical). Default is 0.015.
    sbar_height : float, optional
        Scalebar thickness, as a fraction of the figure height (horizontal)
        or width (vertical). Default is 0.015.
    fontsize : float, optional
        Label font size. Default is None, which uses the nature.mplstyle size.
    show : bool, optional
        Call ``plt.show()`` at the end (default True). Pass False to draw
        without displaying, e.g. on a ``matplotlib.figure.Figure`` that is
        saved to a file.

    Returns
    -------
    matplotlib.axes.Axes
        The axes holding the image.

    Notes
    -----
    The image axes is sized to exactly match the image aspect ratio, so the
    scalebar can be laid out in figure-fraction coordinates (fig.transFigure)
    independent of how rectangular the image is.
    """
    with plt.style.context(NATURE_STYLE):
        if vmin is None:
            vmin = image.min()
        if vmax is None:
            vmax = image.max()

        y_range, x_range = image.shape[:2]

        if sbar_orientation == 'auto':
            sbar_orientation = 'vertical' if y_range > x_range else 'horizontal'
        if sbar_orientation not in ('horizontal', 'vertical'):
            raise ValueError("sbar_orientation must be 'auto', 'horizontal' or 'vertical'")
        vertical = sbar_orientation == 'vertical'

        # --- Fit the image box into the figure, leaving a strip for the scalebar ---
        # Horizontal bar: strip along the bottom. Vertical bar: strip along the right.
        fig_w, fig_h = fig.get_size_inches()
        if vertical:
            avail_w, avail_h = 1 - sbar_space, 1.0
        else:
            avail_w, avail_h = 1.0, 1 - sbar_space
        img_aspect = y_range / x_range              # height / width in pixels
        ax_w = avail_w                              # try full available width first
        ax_h = ax_w * fig_w * img_aspect / fig_h    # matching height in figure fraction
        if ax_h > avail_h:                          # too tall: shrink to fit height
            ax_h = avail_h
            ax_w = ax_h * fig_h / (img_aspect * fig_w)
        # Centre the (image + scalebar strip) block in the figure
        if vertical:
            ax_x0 = (1 - ax_w - sbar_space) / 2
            ax_y0 = (1 - ax_h) / 2
        else:
            ax_x0 = (1 - ax_w) / 2
            ax_y0 = (1 - ax_h - sbar_space) / 2 + sbar_space

        fig_ax = fig.add_axes([ax_x0, ax_y0, ax_w, ax_h])
        fig_ax.imshow(image, norm = norm, cmap = cmap, vmin = vmin, vmax = vmax,
                      interpolation = interpolation, aspect = 'equal')
        fig_ax.axis("off")

        # --- Scalebar, all in figure-fraction coordinates ---
        n_pix = y_range if vertical else x_range       # pixels along the bar direction
        if sbar_length is None:
            sbar_length = _nice_length(0.25 * dr * n_pix)
        label_unit = unit if dimension == 'real-space' else fr"{unit}$^{{-1}}$"
        label = f"{sbar_length:g} {label_unit}"

        if vertical:
            # Bar to the right of the image, bottom-aligned; pad/thickness are
            # fractions of the figure width.
            sbar_len = sbar_length / (dr * n_pix) * ax_h   # figure fraction of height
            sbar_x0 = ax_x0 + ax_w + sbar_pad
            sbar_y0 = ax_y0
            rect = (sbar_x0, sbar_y0), sbar_height, sbar_len
            text_kw = dict(
                x = sbar_x0 + sbar_height + sbar_pad / 2,
                y = sbar_y0 + sbar_len / 2,
                rotation = 90,
                horizontalalignment = 'left',
                verticalalignment = 'center',
            )
        else:
            # Bar below the image, right-aligned; pad/thickness are fractions
            # of the figure height.
            sbar_len = sbar_length / (dr * n_pix) * ax_w   # figure fraction of width
            sbar_x0 = ax_x0 + ax_w - sbar_len
            sbar_y0 = ax_y0 - sbar_pad - sbar_height
            rect = (sbar_x0, sbar_y0), sbar_len, sbar_height
            text_kw = dict(
                x = sbar_x0 + sbar_len / 2,
                y = sbar_y0 - sbar_pad / 2,
                horizontalalignment = 'center',
                verticalalignment = 'top',
            )

        fig.add_artist(plt.Rectangle(
            *rect,
            color = 'k',
            transform = fig.transFigure,
            clip_on = False,
            linewidth = 0,
        ))
        fig.text(s = label, transform = fig.transFigure, fontsize = fontsize, **text_kw)

    if show:
        plt.show()
    return fig_ax


def _nice_length(x):
    """Round x down to the nearest 1, 2 or 5 x 10^n."""
    if x <= 0:
        return x
    exp = np.floor(np.log10(x))
    base = 10 ** exp
    for m in (5, 2, 1):
        if m * base <= x:
            return float(m * base)
    return float(base)



"""
Interactive Plotting
"""
class SliceViewer:
    # Keep the return value bound to a variable (e.g. `viewer = PtychoSliceViewer(...)`).
    # Calling this bare and unassigned lets Python garbage-collect the instance right
    # after construction, which can silently kill the Slider/Button widgets before they render.
    def __init__(
            self,
            img_stack
    ):
        self.img_stack = img_stack
        self.num_slices = img_stack.shape[0]
        self.image_shape = img_stack.shape[1:]
        w_2d = window('hann', self.image_shape)
        self.fft_slice_by_slice_abs = np.array([np.abs(np.fft.fftshift(np.fft.fft2(img_stack[i]*w_2d))) for i in range(self.num_slices)])
        self.img_vmin, self.img_vmax = img_stack.min(), img_stack.max()
        self.fft_vmin, self.fft_vmax = self.fft_slice_by_slice_abs.min(), self.fft_slice_by_slice_abs.max()

        self.fig, (self.ax_img, self.ax_fft) = plt.subplots(1, 2)
        self.fig.subplots_adjust(bottom = 0.25, left = 0.13, right = 0.78)

        for ax in (self.ax_img, self.ax_fft):
            ax.set_axis_off()

        frame_ax = self.fig.add_axes((0.18, 0.16, 0.64, 0.03))
        left_range_ax = self.fig.add_axes((0.1, 0.25, 0.0225, 0.63))
        right_range_ax = self.fig.add_axes((0.8, 0.25, 0.0225, 0.63))
        reset_ax = self.fig.add_axes((0.84, 0.13, 0.10, 0.05))

        self.img = self.ax_img.imshow(self.img_stack[0], vmin=self.img_vmin, vmax=self.img_vmax, cmap = 'gray')
        self.fft_img = self.ax_fft.imshow(self.fft_slice_by_slice_abs[0], vmin=self.fft_vmin, vmax=self.fft_vmax, norm = 'log', cmap = 'gray')

        self.frame_slider = Slider(
            frame_ax,
            "Frame",
            valmin=0,
            valmax=self.num_slices-1,
            valinit=0,
            valstep=1,
            handle_style = {
                'facecolor': 'lightblue',
                'edgecolor': 'black',
                'size':5
            }
        )

        self.img_vlim = RangeSlider(
            left_range_ax,
            "vlim",
            valmin=float(self.img_vmin),
            valmax=float(self.img_vmax),
            valinit=(self.img_vmin, self.img_vmax),
            orientation = 'vertical',
            handle_style = {
                            'facecolor': 'lightblue',
                            'edgecolor': 'black',
                            'size':5
                        }
        )

        self.fft_vlim = RangeSlider(
            right_range_ax,
            "vlim",
            valmin=float(self.fft_vmin),
            valmax=float(self.fft_vmax),
            valinit=(self.fft_vmin, self.fft_vmax),
            orientation = 'vertical',
            handle_style = {
                            'facecolor': 'lightblue',
                            'edgecolor': 'black',
                            'size':5
                        }
        )

        self.reset_button = Button(
            reset_ax,
            "Reset",
        )

        self.frame_slider.on_changed(self._update)
        self.img_vlim.on_changed(self._update)
        self.fft_vlim.on_changed(self._update)
        self.reset_button.on_clicked(self._reset)

        self._update()
        plt.show()

    def _update(self, _= None):
        frame = int(self.frame_slider.val)
        self.img.set_data(self.img_stack[frame])
        self.fft_img.set_data(self.fft_slice_by_slice_abs[frame])

        self.img.set_clim(*self.img_vlim.val)
        self.fft_img.set_clim(*self.fft_vlim.val)

        self.fig.suptitle(f"Frame {frame}")
        self.fig.canvas.draw_idle()
        #self.fig.canvas.blit()

    def _reset(self, _event):
        self.frame_slider.reset()
        self.img_vlim.reset()
        self.fft_vlim.reset()

    def show(self):
        plt.show()


class SoftBandPassFilter:
    # Keep the return value bound to a variable (e.g. `viewer = PtychoSliceViewer(...)`).
    # Calling this bare and unassigned lets Python garbage-collect the instance right
    # after construction, which can silently kill the Slider/Button widgets before they render.
    def __init__(
            self,
            img
    ):
        self.img = img
        self.image_shape = img.shape[1:]

        self.img_fft = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))
        self.img_fft_abs = np.abs(self.img_fft)


        self.img_vmin, self.img_vmax = img.min(), img.max()
        self.fft_vmin, self.fft_vmax = self.img_fft_abs.min(), self.img_fft_abs.max()

        self.fig, (self.ax_img, self.ax_fft) = plt.subplots(1, 2, figsize=(10, 8))
        self.fig.subplots_adjust(bottom = 0.25, left = 0.13, right = 0.78)

        for ax in (self.ax_img, self.ax_fft):
            ax.set_axis_off()

        freq_ax = self.fig.add_axes((0.18, 0.16, 0.5, 0.03))
        left_range_ax = self.fig.add_axes((0.1, 0.25, 0.0225, 0.63))
        right_range_ax = self.fig.add_axes((0.8, 0.25, 0.0225, 0.63))
        reset_ax = self.fig.add_axes((0.84, 0.2, 0.10, 0.05))

        self.img = self.ax_img.imshow(self.img, vmin=self.img_vmin, vmax=self.img_vmax, cmap = 'gray')
        self.fft_img = self.ax_fft.imshow(self.img_fft_abs, vmin=self.fft_vmin, vmax=self.fft_vmax, norm = 'log', cmap = 'gray')

        self.frequency_slide = Slider(
            freq_ax,
            "Frequency (Nyquist)",
            valmin=0,
            valmax=np.sqrt(2),
            valinit=1,
            valstep=0.01,
            handle_style = {
                'facecolor': 'lightblue',
                'edgecolor': 'black',
                'size':5
            }
        )

        self.img_vlim = RangeSlider(
            left_range_ax,
            "vlim",
            valmin=float(self.img_vmin),
            valmax=float(self.img_vmax),
            valinit=(self.img_vmin, self.img_vmax),
            orientation = 'vertical',
            handle_style = {
                            'facecolor': 'lightblue',
                            'edgecolor': 'black',
                            'size':5
                        }
        )

        self.fft_vlim = RangeSlider(
            right_range_ax,
            "vlim",
            valmin=float(self.fft_vmin),
            valmax=float(self.fft_vmax),
            valinit=(self.fft_vmin, self.fft_vmax),
            orientation = 'vertical',
            handle_style = {
                            'facecolor': 'lightblue',
                            'edgecolor': 'black',
                            'size':5
                        }
        )

        self.reset_button = Button(
            reset_ax,
            "Reset",
        )

        self.frequency_slide.on_changed(self._update)
        self.img_vlim.on_changed(self._update)
        self.fft_vlim.on_changed(self._update)
        self.reset_button.on_clicked(self._reset)

        self._update()
        plt.show()

    def _filter(self, _=None):
        # Apply a soft band-pass filter based on the frequency slider value
        sigma_nyquist = self.frequency_slide.val
        fft = self.img_fft

        fy = np.fft.fftshift(np.fft.fftfreq(fft.shape[0]))/0.5
        fx = np.fft.fftshift(np.fft.fftfreq(fft.shape[1]))/0.5

        fxx, fyy = np.meshgrid(fx, fy)
        fr = np.sqrt(fxx**2 + fyy**2)

        H = np.exp(-0.5*(fr/sigma_nyquist)**2)

        fft_filtered = fft * H
        ifft_filtered = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(fft_filtered)))

        return fft_filtered, ifft_filtered


    def _update(self, _= None):
        # Update the color limits based on the range sliders
        fft_filtered, ifft_filtered = self._filter()

        self.img.set_clim(*self.img_vlim.val)
        self.fft_img.set_clim(*self.fft_vlim.val)

        self.fft_img.set_data(np.abs(fft_filtered))
        self.img.set_data(np.abs(ifft_filtered))

        self.fig.canvas.draw_idle()

    def _reset(self, _event):
        self.frequency_slide.reset()
        self.img_vlim.reset()
        self.fft_vlim.reset()

    def show(self):
        plt.show()
