import os, pathlib

STYLE_SHEETS = pathlib.Path(__file__).resolve().parent / 'style-sheets'

REPO = pathlib.Path(__file__).resolve().parents[2]
# lab notebook (Obsidian), mirrors the folders of the repo
NOTEBOOK = pathlib.Path(os.environ.get(
    'STATEMOD_NOTEBOOK',
    '~/Documents/Notebook/Projects/Movitz-Postdoc/thalamo-cortical-Ntwk')).expanduser()


def notes_dir(path):
    """
    folder of the lab notebook mirroring `path` (a folder or file of the repo),
    e.g. circuits/oscill -> NOTEBOOK/circuits/oscill (created if needed)
    """
    path = pathlib.Path(path).resolve()
    if path.is_file():
        path = path.parent
    d = NOTEBOOK / path.relative_to(REPO)
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_fig(fig, path, filename, dpi=150):
    """ save `fig` as `filename` in the notebook folder mirroring `path` """
    f = notes_dir(path) / filename
    fig.savefig(f, dpi=dpi)
    print('[ok] figure saved as', f)
    return f


def set_style(label='dark'):
    """
    matplotlib style: a sheet of style-sheets/ ('dark', matching
    utils/plot_tools' dark style) or any matplotlib style name ('default', ...)
    """
    import matplotlib.pyplot as plt
    sheet = STYLE_SHEETS / ('%s.mplstyle' % label)
    plt.style.use(str(sheet) if sheet.exists() else label)


def main() -> None:
    print("Hello from statemod-network!")
