"""Pen-and-paper digits from github.com/kensanata/numbers (CC0, 29 writers)."""
from pathlib import Path
import subprocess

COMMIT = 'fb1f8fb90eddd4c43b22bbbdff7d146cfafc2d3a'
HOME = Path(__file__).resolve().parents[2] / '.cache' / 'numbers'
FITTING_WRITERS = 10    # the first ten by folder name, all Swiss. The other 19 are only ever tested.

def fetch():
    if not any(HOME.glob('0*_*')):
        HOME.mkdir(parents=True, exist_ok=True)
        for step in (['init', '-q'],                       # only the 29 writers' folders: the rest is 3 GB
                     ['remote', 'add', 'origin', 'https://github.com/kensanata/numbers'],
                     ['fetch', '-q', '--depth', '1', '--filter=blob:none', 'origin', COMMIT],
                     ['sparse-checkout', 'set', '--no-cone', '/0*_*/'],
                     ['checkout', '-q', 'FETCH_HEAD']):
            subprocess.run(['git', '-C', str(HOME), *step], check=True)
    return HOME

def scans(fitting):
    """(path, digit, writer) for the ten fitting writers or the 19 test writers."""
    files = sorted(fetch().glob('0*_*/[0-9]/*.png'), key=str)
    writers = sorted({f.parts[-3] for f in files})
    keep = set(writers[:FITTING_WRITERS] if fitting else writers[FITTING_WRITERS:])
    return [(f, int(f.parts[-2]), f.parts[-3]) for f in files if f.parts[-3] in keep]
