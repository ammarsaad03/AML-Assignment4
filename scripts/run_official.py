"""Run an official training/test script UNCHANGED, with Windows / PyTorch-2.x compatibility settings.

    python scripts/run_official.py <path/to/official_script.py> [official arguments ...]

What it does (no repository file is ever edited):
  * working directory and sys.path = the script's folder (official scripts use relative imports/paths);
  * OPENBLAS_NUM_THREADS=1 (8 GB RAM / Windows commit limit, see Assignment 2 README);
  * TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1: PyTorch >= 2.6 defaults torch.load to weights_only=True, which rejects the
    URetinex-Net++ checkpoints (they also store an argparse Namespace);
  * if the script defines create_suffix() (URetinex-Net++ unfolding/adjustment training), its result is passed through
    windows_safe(): the official names contain ':' ("Loss:[...]"), which is illegal in Windows file names (NTFS would
    silently write an alternate data stream). Only ':' and the other characters Windows forbids are replaced; the
    folder/checkpoint names are otherwise identical.
    The official names are also ~150 characters and are repeated in TensorBoard's event-file name, which exceeds
    Windows' 260-character path limit (LongPathsEnabled = 0 on this machine). Names longer than 60 characters are
    therefore shortened to "<first 40 characters>-<md5[:8]>"; the full official name is printed to the log.
    File names only: training is not affected.
  * DataLoaders with workers get persistent_workers=True (our speed setting for every model, docs/protocol.md section 1).
    The official URetinex-Net++ scripts create their loaders once but let PyTorch restart the 4 worker processes at
    every epoch; on Windows (spawn) that costs ~20-37 s per epoch for ~3 s of training (LOL-v2), i.e. a 4 h run would
    take ~20 h. Same data, same order rules, same steps: only the workers are kept alive between epochs.
  * if URETINEX_MAX_RATIO is set (train_uretinex.py, adjustment stage): the training ratio of URetinex-Net++'s
    AdjustModel.get_ratio is capped (see cap_adjust_ratio). A training change, not only compatibility: protocol 5.
"""
import ast
import hashlib
import os
import runpy
import sys

WINDOWS_BAD = {':': '=', '*': '_', '?': '_', '"': "'", '<': '(', '>': ')', '|': '_'}
MAX_NAME = 60


def windows_safe(x):
    if isinstance(x, str):
        s = ''.join(WINDOWS_BAD.get(c, c) for c in x)
        if len(s) > MAX_NAME:
            short = s[:40].rstrip('-_.+ ') + '-' + hashlib.md5(x.encode()).hexdigest()[:8]
            print(f'[run_official] name shortened: {short}  <=  {x}', flush=True)
            s = short
        return s
    if isinstance(x, tuple):
        return tuple(windows_safe(v) for v in x)
    return x


def keep_workers_alive():
    import torch.utils.data as tud

    class PersistentDataLoader(tud.DataLoader):
        def __init__(self, *args, **kwargs):
            if kwargs.get('num_workers', 0) > 0:
                kwargs.setdefault('persistent_workers', True)
            super().__init__(*args, **kwargs)

    tud.DataLoader = PersistentDataLoader  # official scripts import it afterwards: `from torch.utils.data import DataLoader`


def cap_adjust_ratio(cap):
    """URetinex-Net++ adjustment stage (user decision 2026-11-26): the official AdjustModel.get_ratio uses the patch
    mean of L_high / (L_low + 0.0001) as the training ratio. On near-black patches L_low ~ 0 and the ratio reaches
    thousands; the UHD-LL run diverged to NaN that way (loss ~5e2 at step 6087, ~4e8 at 6280). The ratio is capped
    at `cap` (realistic ratios: 3-9 on LOL-v2; test-time ratio chosen from 2-15). Every capped patch is logged."""
    import model as M  # the official model.py (cwd / sys.path = repo folder); later `import model` reuses this module
    official = M.AdjustModel.get_ratio
    state = {"n": 0}

    def get_ratio(self, high_l, low_l):
        r = official(self, high_l, low_l)
        over = r.flatten(1).max(1)[0] > cap
        if over.any():
            state["n"] += int(over.sum())
            print(f"[run_official] ratio cap: {[round(v, 1) for v in r.flatten(1).max(1)[0][over].tolist()]} -> {cap} "
                  f"(capped patches so far: {state['n']})", flush=True)
        return r.clamp(max=cap)

    M.AdjustModel.get_ratio = get_ratio


def is_main_guard(node):
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == '__name__')


def main():
    script = os.path.abspath(sys.argv[1])
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
    folder = os.path.dirname(script)
    os.chdir(folder)
    sys.path.insert(0, folder)
    sys.argv = [script] + sys.argv[2:]
    keep_workers_alive()
    if os.environ.get('URETINEX_MAX_RATIO'):
        cap_adjust_ratio(float(os.environ['URETINEX_MAX_RATIO']))

    with open(script, encoding='utf-8') as f:
        tree = ast.parse(f.read(), filename=script)
    if not any(isinstance(n, ast.FunctionDef) and n.name == 'create_suffix' for n in tree.body):
        runpy.run_path(script, run_name='__main__')  # nothing to adapt
        return

    body = [n for n in tree.body if not is_main_guard(n)]
    guard = [n for n in tree.body if is_main_guard(n)]
    ns = {'__name__': '__main__', '__file__': script}
    exec(compile(ast.Module(body=body, type_ignores=[]), script, 'exec'), ns)
    official = ns['create_suffix']
    ns['create_suffix'] = lambda *a, **k: windows_safe(official(*a, **k))
    for g in guard:
        exec(compile(ast.Module(body=g.body, type_ignores=[]), script, 'exec'), ns)


if __name__ == '__main__':
    main()
