"""Notebook helpers: show saved figures at screen resolution and print tables."""
import io
import pandas as pd
from IPython.display import display, Image as IPImage
from PIL import Image
from .config import FIG, TAB


def show(name, width=1250):
    """Display figures/<name>.png downsized for the notebook (the 300-dpi original stays on disk)."""
    im = Image.open(FIG / f"{name}.png").convert("RGB")
    if im.size[0] > width:
        im = im.resize((width, int(im.size[1] * width / im.size[0])), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    display(IPImage(data=buf.getvalue()))


def table(name, rows=None):
    df = pd.read_csv(TAB / f"{name}.csv")
    display(df if rows is None else df.head(rows))
    return df
