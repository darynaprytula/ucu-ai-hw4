COLORS = ['#9370DB', '#50C878', '#FF69B4', '#6A4BC4', '#2E9E63', '#D6408C', '#B9A3EC', '#9BE3B9', '#FFB3D9']

try:
    import plotly.io as pio
except ImportError:
    pio = None

if pio is not None:
    for name in ('plotly', 'plotly_white'):
        pio.templates[name].layout.colorway = COLORS
