"""
Local standalone version of ipmag.plot_poles_colorbar and its dependencies
(plot_poles, equi, shoot) extracted from PmagPy.

This module exists so that the colorbar fix can be used without waiting for
a new PmagPy pip release. The only change relative to the PmagPy version
is in plot_poles_colorbar where the colorbar creation is fixed for
compatibility with recent matplotlib versions:
  - replaced ``sm._A = []`` with ``sm.set_array([])``
  - use ``map_axis.get_figure().colorbar(...)`` instead of
    ``plt.colorbar(...)`` so the correct figure is always used
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

try:
    import cartopy.crs as ccrs
    has_cartopy = True
except ImportError:
    has_cartopy = False


# ---------------------------------------------------------------------------
# Helper: shoot  (used by equi)
# ---------------------------------------------------------------------------
def shoot(lon, lat, azimuth, maxdist=None):
    """
    Attempt to calculate the endpoint of a great-circle arc.
    Used by *equi* to draw A95 error ellipses around paleomagnetic poles.
    (from: http://www.geophysique.be/2011/02/20/matplotlib-basemap-tutorial-09-drawing-circles/)
    """
    glat1 = lat * np.pi / 180.
    glon1 = lon * np.pi / 180.
    s = maxdist / 1.852
    faz = azimuth * np.pi / 180.

    EPS = 0.00000000005

    a = 6378.13 / 1.852
    f = 1 / 298.257223563
    r = 1 - f
    tu = r * np.tan(glat1)
    sf = np.sin(faz)
    cf = np.cos(faz)
    if cf == 0:
        b = 0.
    else:
        b = 2. * np.arctan2(tu, cf)

    cu = 1.0 / np.sqrt(1 + tu * tu)
    su = tu * cu
    sa = cu * sf
    c2a = 1 - sa * sa
    x = 1. + np.sqrt(1. + c2a * (1. / (r * r) - 1.))
    x = (x - 2.0) / x
    c = 1. - x
    c = (x * x / 4. + 1.) / c
    d = (0.375 * x * x - 1.) * x
    tu = s / (r * a * c)
    y = tu
    c = y + 1
    while (np.abs(y - c) > EPS):
        sy = np.sin(y)
        cy = np.cos(y)
        cz = np.cos(b + y)
        e = 2. * cz * cz - 1.
        c = y
        x = e * cy
        y = e + e - 1.
        y = (((sy * sy * 4. - 3.) * y * cz * d / 6. + x) *
             d / 4. - cz) * sy * d + tu

    b = cu * cy * cf - su * sy
    c = r * np.sqrt(sa * sa + b * b)
    d = su * cy + cu * sy * cf
    glat2 = (np.arctan2(d, c) + np.pi) % (2 * np.pi) - np.pi
    c = cu * cy - su * sy * cf
    x = np.arctan2(sy * sf, c)
    c = ((-3. * c2a + 4.) * f + 4.) * c2a * f / 16.
    d = ((e * cy * c + cz) * sy * c + y) * sa
    glon2 = ((glon1 + x - (1. - c) * d * f + np.pi) % (2 * np.pi)) - np.pi

    baz = (np.arctan2(sa, b) + np.pi) % (2 * np.pi)

    glon2 *= 180.0 / np.pi
    glat2 *= 180.0 / np.pi
    baz *= 180.0 / np.pi

    return (glon2, glat2, baz)


# ---------------------------------------------------------------------------
# Helper: equi  (used by plot_poles)
# ---------------------------------------------------------------------------
def equi(map_axis, centerlon, centerlat, radius, color,
         alpha=1.0, outline=True, fill=False, lw=1):
    """
    Draw an A95 error ellipse on a cartopy map axis using *shoot*.
    """
    if not has_cartopy:
        print('-W- cartopy must be installed to run equi')
        return

    glon1 = centerlon
    glat1 = centerlat
    X = []
    Y = []
    for azimuth in range(0, 360):
        glon2, glat2, baz = shoot(glon1, glat1, azimuth, radius)
        X.append(glon2)
        Y.append(glat2)
    X.append(X[0])
    Y.append(Y[0])
    X = X[::-1]
    Y = Y[::-1]

    if not fill:
        plt.plot(X, Y, color=color,
                 transform=ccrs.Geodetic(), alpha=alpha, lw=lw)
    else:
        XY = np.stack([X, Y], axis=1)
        if outline:
            circle_edge = Polygon(XY,
                                  edgecolor=color, facecolor='none',
                                  transform=ccrs.Geodetic())
            map_axis.add_patch(circle_edge)
        circle_face = Polygon(XY,
                              edgecolor='none', facecolor=color, alpha=alpha,
                              transform=ccrs.Geodetic())
        map_axis.add_patch(circle_face)


# ---------------------------------------------------------------------------
# plot_poles  (used by plot_poles_colorbar)
# ---------------------------------------------------------------------------
def plot_poles(map_axis, plon, plat, A95, label='', color='k', edgecolor='k',
               marker='o', markersize=20, legend='no', outline=True,
               filled_pole=False, fill_color='k', fill_alpha=1.0,
               alpha=1.0, zorder=101, lw=1):
    """
    Plot paleomagnetic poles and A95 error ellipses on a cartopy map axis.
    """
    if not has_cartopy:
        print('-W- cartopy must be installed to run plot_poles')
        return

    map_axis.scatter(plon, plat, marker=marker,
                     color=color, edgecolors=edgecolor, s=markersize,
                     label=label, zorder=zorder,
                     transform=ccrs.PlateCarree(), alpha=alpha)
    if not filled_pole:
        if isinstance(color, str):
            for n in range(0, len(A95)):
                A95_km = A95[n] * 111.32
                equi(map_axis, plon[n], plat[n], A95_km, color,
                     alpha=alpha, lw=lw)
        else:
            for n in range(0, len(A95)):
                A95_km = A95[n] * 111.32
                equi(map_axis, plon[n], plat[n], A95_km, color[n],
                     alpha=alpha, lw=lw)
    elif filled_pole:
        if isinstance(fill_color, str):
            for n in range(0, len(A95)):
                A95_km = A95[n] * 111.32
                equi(map_axis, plon[n], plat[n], A95_km, fill_color,
                     alpha=fill_alpha, outline=outline, fill=True, lw=lw)
        else:
            for n in range(0, len(A95)):
                A95_km = A95[n] * 111.32
                equi(map_axis, plon[n], plat[n], A95_km, fill_color[n],
                     alpha=fill_alpha, outline=outline, fill=True, lw=lw)

    if legend == 'yes':
        plt.legend(loc=2)


# ---------------------------------------------------------------------------
# plot_poles_colorbar  (the fixed version)
# ---------------------------------------------------------------------------
def plot_poles_colorbar(map_axis, plons, plats, A95s, colorvalues, vmin, vmax,
                        colormap='viridis', edgecolor='k', marker='o',
                        markersize=20, alpha=1.0, colorbar=True,
                        colorbar_label='pole age (Ma)',
                        outline='True', filled_pole=False, fill_alpha=1.0,
                        lw=1):
    """
    Plot multiple paleomagnetic poles coloured by *colorvalues* and,
    optionally, add a horizontal colorbar.

    This is a local copy of ``ipmag.plot_poles_colorbar`` with the colorbar
    creation fixed for compatibility with recent matplotlib (>= 3.5).
    """
    if not has_cartopy:
        print('-W- cartopy must be installed to run plot_poles_colorbar')
        return

    color_mapping = plt.cm.ScalarMappable(
        cmap=colormap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    colors = color_mapping.to_rgba(colorvalues).tolist()

    plot_poles(map_axis, plons, plats, A95s,
               label='', color=colors, edgecolor=edgecolor, marker=marker,
               markersize=markersize, filled_pole=filled_pole, outline=outline,
               fill_color=colors, fill_alpha=fill_alpha, alpha=alpha, lw=lw)

    if colorbar:
        sm = plt.cm.ScalarMappable(
            cmap=colormap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
        sm.set_array([])  # was sm._A = [] which uses a private attribute
        fig = map_axis.get_figure()
        fig.colorbar(sm, orientation='horizontal', shrink=0.8,
                     pad=0.05, label=colorbar_label, ax=map_axis)
