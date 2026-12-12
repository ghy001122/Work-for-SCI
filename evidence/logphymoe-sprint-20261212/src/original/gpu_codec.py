"""Local two-dimensional adapter; calibrated monochrome charts without axes or margins."""
import numpy as np
from PIL import Image, ImageDraw

HEIGHT, WIDTH = 256, 2048

def render_spectrum(axis, intensity, mask):
    """Return uint8 grayscale. Missing intervals are blank, including their boundaries."""
    axis = np.asarray(axis, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    valid = np.flatnonzero(mask)
    if not len(valid) or not np.isfinite(intensity[valid]).all():
        raise ValueError("No finite visible spectrum")
    y = intensity[valid]
    y = (y-y.min()) / np.ptp(y) if np.ptp(y) > 0 else np.zeros_like(y)
    px = np.rint((axis[valid]-axis[0]) / (axis[-1]-axis[0]) * (WIDTH-1)).astype(int)
    py = np.rint((1-y)*(HEIGHT-1)).astype(int)
    image = Image.new("L", (WIDTH, HEIGHT), 255)
    draw = ImageDraw.Draw(image)
    for block in np.split(np.arange(len(valid)), np.where(np.diff(valid)>1)[0]+1):
        coords = list(zip(px[block].tolist(), py[block].tolist()))
        if len(coords)==1:
            draw.point(coords[0], fill=0)
        else:
            draw.line(coords, fill=0, width=1)
    return np.asarray(image)

def read_spectrum(axis, img01):
    """Return intensity and readable-bin flag. Blank bins use zero for transparent scoring."""
    a = np.asarray(img01, dtype=np.float32)
    if a.shape != (HEIGHT, WIDTH) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Expected finite calibrated grayscale [0,1], shape 256x2048")
    weights = a.max(axis=0,keepdims=True) - a
    mass = weights.sum(axis=0)
    valid = mass > 1e-7
    axis = np.asarray(axis, dtype=float)
    heights = np.linspace(1,0,HEIGHT,dtype=np.float32) @ weights
    heights = np.divide(heights,mass,out=np.zeros_like(mass),where=valid)
    col = (axis-axis[0])/(axis[-1]-axis[0])*(WIDTH-1)
    lo,hi = np.floor(col).astype(int),np.ceil(col).astype(int)
    ok = valid[lo] & valid[hi]
    out = np.interp(col,np.arange(WIDTH),heights).astype(np.float32)
    out[~ok] = 0
    return out,ok

# The curve functions above remain the default for already archived CPU experiments.
# The new GPU runner selects a codec explicitly and freezes it with its checkpoint.
CODEC_VERSION = {'stripe':'historical-gray-rows/project-uniform-axis-v1',
                 'curve':'white-1px-trace/minmax/column-darkness-centroid-v1'}

def stripe_pixels(intensity):
    """One historical row; matches plt.imsave(...,cmap='gray') for nonconstant normalized input."""
    from matplotlib import colormaps
    return colormaps['gray'](np.asarray(intensity),bytes=True)[...,0]

def uniform_axis(axis):
    axis=np.asarray(axis,dtype=float)
    if axis.ndim!=1 or len(axis)<2 or not np.isfinite(axis).all():
        raise ValueError('Expected finite uniform project grid')
    step=np.diff(axis)
    if step[0]<=0 or not np.allclose(step,step[0],rtol=1e-5,atol=1e-7):
        raise ValueError('Common-axis stripe adapter requires a uniform grid')
    return axis

def render_codec(codec,axis,intensity,mask):
    if codec=='curve':return render_spectrum(axis,intensity,mask)
    if codec!='stripe':raise ValueError('Unknown image codec')
    axis=uniform_axis(axis);m=np.asarray(mask);y=np.asarray(intensity)
    if m.dtype!=bool or m.shape!=axis.shape or y.shape!=m.shape or not m.any() or not np.isfinite(y[m]).all():
        raise ValueError('Invalid source spectrum for stripe renderer')
    observed=y[m];row=np.zeros(len(y),dtype=float)
    if np.ptp(observed)>0:row[m]=(observed-observed.min())/np.ptp(observed)
    # Encode missing/out-of-band cells as normalized zero, so their pixels are black.
    # In a measured spectrum projection this is not the original native-index padding.
    gray=stripe_pixels(row)
    expanded=Image.fromarray(gray[None,:]).resize((WIDTH,1),Image.Resampling.BILINEAR)
    return np.repeat(np.asarray(expanded),HEIGHT,axis=0)

def read_codec(codec,axis,img01):
    if codec=='curve':return read_spectrum(axis,img01)
    if codec!='stripe':raise ValueError('Unknown image codec')
    axis=uniform_axis(axis);a=np.asarray(img01,dtype=np.float32)
    if a.shape!=(HEIGHT,WIDTH) or not np.isfinite(a).all() or np.min(a)<0 or np.max(a)>1:
        raise ValueError('Expected a 256x2048 finite grayscale image in [0,1]')
    row=a.mean(axis=0,dtype=np.float64)
    # Pixel centers under PIL resize. Nonidentical generated rows are averaged.
    centers=(np.arange(len(axis))+.5)*WIDTH/len(axis)-.5
    pred=np.interp(centers,np.arange(WIDTH),row).astype(np.float32)
    return pred,np.ones(len(axis),dtype=bool)
