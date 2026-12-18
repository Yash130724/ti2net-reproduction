"""Writes the three cross-dataset extraction notebooks (D036). Run from the Ti2net folder:

    python kaggle/build_cross_notebooks.py

The notebooks embed src/extract_ids.py and src/merge_ids.py as they are now, so rebuild after changing either.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")


def script_cell(name):
    return f"%%writefile /kaggle/working/src/{name}\n" + open(os.path.join(SRC, name), encoding="utf-8").read()


COMMON = r'''
import csv, glob, os, re, shutil, subprocess, sys, time
import numpy as np

ROOT = os.environ.get('TI2_INPUT', '/kaggle/input')
WORK = os.environ.get('TI2_WORK', '/kaggle/working')
os.makedirs(os.path.join(WORK, 'src'), exist_ok=True)
EXTRACT = os.path.join(WORK, 'src', 'extract_ids.py')
MERGE   = os.path.join(WORK, 'src', 'merge_ids.py')
DETECT_HEIGHT, UPSAMPLE = 360, 0     # same detection setting as our FF++ vectors (decision D022)
MIN_EVAL_FRAMES = 127                # a video needs this many vectors to give one test window

def find(pattern):
    hits = glob.glob(os.path.join(ROOT, pattern), recursive=True)
    assert hits, f'not found under {ROOT}: {pattern} -- is the input attached?'
    return hits[0]

WEIGHTS = find('**/pretrained/resnet18_110.pth')
REPO = os.path.dirname(os.path.dirname(WEIGHTS))
assert os.path.exists(os.path.join(REPO, 'models', 'resnet.py')), 'ti2net-assets is incomplete'
print('assets:', REPO, '| cpu cores:', os.cpu_count())
'''

DLIB = r'''
try:
    import dlib
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'dlib'], check=True)
    import dlib
print('dlib', dlib.__version__)
'''

# Shared by all three notebooks. Needs: DATASET, IN_DIRS, EXPECTED_NAMES {set: [video names without .mp4]},
# REAL_SETS, FAKE_SETS, NOTES (lines for the report).
FINISH = r'''
def finish():
    """Check that every expected video was extracted, then write the six merged files and a report."""
    report = list(NOTES)
    def say(*a):
        line = ' '.join(str(x) for x in a)
        print(line); report.append(line)

    complete, zero, short = True, [], []
    for s in REAL_SETS + FAKE_SETS:
        files, logs = {}, {}
        for d in IN_DIRS:
            for f in glob.glob(os.path.join(d, s, '*.npy')):
                if not f.endswith('.tmp.npy'):
                    files.setdefault(os.path.splitext(os.path.basename(f))[0], f)
            lp = os.path.join(d, s, '_log.csv')
            if os.path.exists(lp):
                for r in csv.DictReader(open(lp)):
                    logs[r['video']] = {k: int(r[k]) for k in ['frames', 'faces', 'no_face', 'multi_face', 'fallback']}
        want = EXPECTED_NAMES[s]
        missing = [n for n in want if n not in files]
        extra = sorted(set(files) - set(want))
        lens = {n: np.load(files[n], mmap_mode='r').shape[0] for n in want if n in files}
        tot = {k: sum(logs[n][k] for n in lens if n in logs) for k in ['frames', 'faces', 'no_face', 'multi_face', 'fallback']}
        say(f'[{s}] done {len(lens)} of {len(want)} videos | vectors {sum(lens.values())} | {tot}')
        if lens:
            v = np.array(list(lens.values()))
            say(f'[{s}] vectors per video: shortest {int(v.min())}, median {int(np.median(v))}, longest {int(v.max())}')
        mism = [n for n in lens if n in logs and logs[n]['faces'] != lens[n]]
        if mism or extra:
            say(f'[{s}] WARNING: file length differs from the log for {mism[:10]}; unexpected files {extra[:10]}')
        zero += [f'{s}/{n}' for n, l in lens.items() if l == 0]
        short += [f'{s}/{n}' for n, l in lens.items() if 0 < l < MIN_EVAL_FRAMES]
        if missing:
            complete = False
            say(f'[{s}] NOT FINISHED: {len(missing)} videos still to do, e.g. {missing[:5]}')
    say(f'videos with no face at all (cannot be used, left out of the merged files): {len(zero)} {zero}')
    say(f'videos with fewer than {MIN_EVAL_FRAMES} vectors (kept, but give no test window): {len(short)} {short}')
    if not complete:
        say('RESULT: extraction is not complete. Nothing merged. See the first cell for how to continue.')
        return False

    out = os.path.join(WORK, DATASET)
    subprocess.run([sys.executable, MERGE, '--in_dirs', *IN_DIRS, '--out_dir', out, '--real', *REAL_SETS,
                    '--fake', *FAKE_SETS, '--min_len', '0'], check=True)
    rng = np.random.default_rng(0)
    for tag, sets in [('real', REAL_SETS), ('fake', FAKE_SETS)]:
        ids = np.load(os.path.join(out, f'{tag}_ids.npy'), mmap_mode='r')
        lens = np.load(os.path.join(out, f'{tag}_lens.npy'))
        names = open(os.path.join(out, f'{tag}_names.txt')).read().split('\n')
        assert len(names) == len(lens) and int(lens.sum()) == len(ids) and ids.shape[1] == 1024
        n_expected = sum(len(EXPECTED_NAMES[s]) for s in sets) - sum(z.split('/')[0] in sets for z in zero)
        assert len(names) == n_expected, f'{tag}: {len(names)} videos merged, {n_expected} expected'
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        for i in rng.choice(len(lens), min(40, len(lens)), replace=False):
            s, n = names[i].split('/')
            f = [p for d in IN_DIRS for p in [os.path.join(d, s, n + '.npy')] if os.path.exists(p)][0]
            assert np.array_equal(ids[starts[i]:starts[i] + lens[i]], np.load(f)), names[i]
        say(f'{tag}: merged {len(lens)} videos, {len(ids)} vectors, finite {bool(np.isfinite(ids[::97]).all())}, spot check passed')
        del ids
    os.makedirs(os.path.join(out, 'logs'), exist_ok=True)
    for s in REAL_SETS + FAKE_SETS:
        with open(os.path.join(out, 'logs', f'{s}_log.csv'), 'w', newline='') as fh:
            rows = [r for d in IN_DIRS if os.path.exists(os.path.join(d, s, '_log.csv'))
                    for r in csv.reader(open(os.path.join(d, s, '_log.csv')))]
            csv.writer(fh).writerows(rows[:1] + [r for r in rows if r and r[0] != 'video'])
    say(f'RESULT: complete. Download the folder {DATASET} from the Output tab.')
    open(os.path.join(out, 'check_report.txt'), 'w').write('\n'.join(report))
    for f in sorted(os.listdir(out)):
        p = os.path.join(out, f)
        if os.path.isfile(p):
            print(f'  {f}  {os.path.getsize(p) / 1e6:.1f} MB')
    return True
'''

CELEB_SETUP = r'''
DATASET  = '__DATASET__'      # name of the output folder
EXPECTED = __EXPECTED__              # number of videos in the official test list of this version
LIMIT    = 0                # 0 = the whole test list. Set 3 for a quick trial (nothing is merged then).
BUDGET_HOURS = 10.5

FOLDERS = {'Celeb-real': ('celeb_real', 'real'), 'YouTube-real': ('youtube_real', 'real'),
           'Celeb-synthesis': ('celeb_synthesis', 'fake')}

def read_list(p):
    return [l.split() for l in open(p) if l.strip()]

lists = sorted(glob.glob(os.path.join(ROOT, '**', 'List_of_testing_videos.txt'), recursive=True))
for p in lists:
    print(len(read_list(p)), 'videos in', p)
good = [p for p in lists if len(read_list(p)) == EXPECTED]
assert len(good) == 1, (f'need exactly one List_of_testing_videos.txt with {EXPECTED} videos (__LONG__); '
                        f'found {len(good)}. Attach the right Celeb-DF version.')
LIST = good[0]

def folder_dir(folder):
    d = os.path.join(os.path.dirname(LIST), folder)
    if os.path.isdir(d):
        return d
    hits = [h for h in glob.glob(os.path.join(ROOT, '**', folder), recursive=True) if os.path.isdir(h)]
    assert len(hits) == 1, f'cannot tell which {folder} folder to use: {hits}'
    return hits[0]

todo, flags = {}, {'real': set(), 'fake': set()}
for flag, rel in read_list(LIST):
    folder, fname = rel.replace('\\', '/').split('/')
    assert folder in FOLDERS, f'unknown folder in the test list: {rel}'
    assert os.path.exists(os.path.join(folder_dir(folder), fname)), f'video in the test list is missing: {rel}'
    todo.setdefault(folder, []).append(fname)
    flags[FOLDERS[folder][1]].add(flag)
# The label comes from the folder name. The number in the list must agree with it (one value per class).
assert len(flags['real']) == 1 and len(flags['fake']) == 1 and flags['real'] != flags['fake'], flags
n_real = sum(len(v) for f, v in todo.items() if FOLDERS[f][1] == 'real')
n_fake = sum(len(v) for f, v in todo.items() if FOLDERS[f][1] == 'fake')
assert n_real + n_fake == EXPECTED and all(len(set(v)) == len(v) for v in todo.values())
print(f'test list: {n_real} real + {n_fake} fake = {EXPECTED} videos |', {f: len(v) for f, v in todo.items()},
      '| list writes', flags['real'], 'for real and', flags['fake'], 'for fake')

OUT = os.path.join(WORK, 'id_vectors', DATASET)
PREVIOUS = [d for d in glob.glob(os.path.join(ROOT, '**', 'id_vectors', DATASET), recursive=True)]
print('earlier outputs attached:', PREVIOUS)
os.makedirs(os.path.join(WORK, 'lists'), exist_ok=True)
'''

CELEB_RUN = r'''
t0 = time.time()
DEADLINE = t0 + BUDGET_HOURS * 3600
for folder, files in todo.items():
    only = os.path.join(WORK, 'lists', FOLDERS[folder][0] + '.txt')
    open(only, 'w').write('\n'.join(files))
    cmd = [sys.executable, EXTRACT, '--videos_dir', folder_dir(folder), '--name', FOLDERS[folder][0], '--out_dir', OUT,
           '--only', only, '--repo', REPO, '--weights', WEIGHTS, '--detect_height', str(DETECT_HEIGHT),
           '--upsample', str(UPSAMPLE), '--deadline', str(DEADLINE)]
    if LIMIT:
        cmd += ['--limit', str(LIMIT)]
    if PREVIOUS:
        cmd += ['--skip_dirs', *PREVIOUS]
    subprocess.run(cmd, check=True)
    if time.time() > DEADLINE:
        print('time budget used up'); break
print(f'extraction time {(time.time() - t0) / 3600:.2f} h')

IN_DIRS = [OUT] + PREVIOUS
REAL_SETS = [FOLDERS[f][0] for f in todo if FOLDERS[f][1] == 'real']
FAKE_SETS = [FOLDERS[f][0] for f in todo if FOLDERS[f][1] == 'fake']
EXPECTED_NAMES = {FOLDERS[f][0]: [os.path.splitext(n)[0] for n in v] for f, v in todo.items()}
NOTES = [f'{DATASET}: __LONG__, official test list ({EXPECTED} videos: {n_real} real, {n_fake} fake)',
         f'list file: {LIST}', f'detection: height {DETECT_HEIGHT}, upsample {UPSAMPLE}, exact fallback (D022)']
if LIMIT:
    print(f'LIMIT = {LIMIT}: trial run, nothing merged. Set LIMIT = 0 for the real run.')
elif finish():
    shutil.copy(LIST, os.path.join(WORK, DATASET, 'List_of_testing_videos.txt'))
    shutil.rmtree(os.path.join(WORK, 'id_vectors'))     # the merged files hold the same vectors
'''

DFD_SETUP = r'''
MODE  = 'extract'     # 'extract' until every video is done, then 'merge'
SHARD = '0/2'         # extract only: '0/2' and '1/2' are the two halves; '0/1' is everything in one session
COMPRESSION = 'c23'   # the compression you downloaded. It is only written into the report: check it is true.
BUDGET_HOURS = 10.5
LIMIT = 0             # extract only: 3 for a quick trial of 3 real + 3 fake videos
REAL_DIR, FAKE_DIR = '', ''      # leave empty: the folders are found from the file names
EXPECT = {'real': 363, 'fake': 3068}     # the full DFD set
ALLOW_OTHER_COUNTS = False       # True only if you decided to use an incomplete copy (must be logged)

DATASET = 'DFD_' + COMPRESSION
OUT = os.path.join(WORK, 'id_vectors', DATASET)
PREVIOUS = [d for d in glob.glob(os.path.join(ROOT, '**', 'id_vectors', DATASET), recursive=True)]
print('earlier outputs attached:', PREVIOUS)
SETS = ['real', 'fake']

if MODE == 'extract':
    # DFD file names: real = 01__exit_phone_room.mp4 ; fake = 01_02__exit_phone_room__YVGY8LOK.mp4
    PAT = {'real': re.compile(r'^\d{2}__.+\.mp4$'), 'fake': re.compile(r'^\d{2}_\d{2}__.+\.mp4$')}
    found = {'real': [], 'fake': []}
    for d, _, fs in os.walk(ROOT):
        mp4 = [f for f in fs if f.endswith('.mp4')]
        for k in SETS:
            if mp4 and all(PAT[k].match(f) for f in mp4):
                found[k].append(d)
    DIRS = {}
    for k, given in [('real', REAL_DIR), ('fake', FAKE_DIR)]:
        if given:
            DIRS[k] = given
        else:
            assert len(found[k]) == 1, (f'found {len(found[k])} folders with DFD {k} videos: {found[k]}. '
                                        f'Set {k.upper()}_DIR by hand in this cell.')
            DIRS[k] = found[k][0]
        names = [os.path.splitext(f)[0] for f in sorted(os.listdir(DIRS[k])) if f.endswith('.mp4')]   # extraction order
        print(f'{k}: {len(names)} videos in {DIRS[k]}')
        assert len(names) == EXPECT[k] or ALLOW_OTHER_COUNTS, \
            f'{k}: {len(names)} videos, the full DFD set has {EXPECT[k]}. This copy is not complete.'
        os.makedirs(OUT, exist_ok=True)
        open(os.path.join(OUT, f'videos_{k}.txt'), 'w').write('\n'.join(names))
else:
    assert PREVIOUS, 'merge: attach the outputs of the extraction versions as inputs'
'''

DFD_RUN = r'''
IN_DIRS = ([OUT] if os.path.isdir(OUT) else []) + PREVIOUS
REAL_SETS, FAKE_SETS = ['real'], ['fake']
EXPECTED_NAMES = {k: open(os.path.join(IN_DIRS[0], f'videos_{k}.txt')).read().split('\n') for k in SETS}
NOTES = [f'{DATASET}: DeepFakeDetection (Google/Jigsaw), compression stated by the user: {COMPRESSION}, '
         f'all videos ({len(EXPECTED_NAMES["real"])} real, {len(EXPECTED_NAMES["fake"])} fake)',
         f'detection: height {DETECT_HEIGHT}, upsample {UPSAMPLE}, exact fallback (D022)']

if MODE == 'extract':
    t0 = time.time()
    DEADLINE = t0 + BUDGET_HOURS * 3600
    for k in SETS:
        cmd = [sys.executable, EXTRACT, '--videos_dir', DIRS[k], '--name', k, '--out_dir', OUT, '--shard', SHARD,
               '--repo', REPO, '--weights', WEIGHTS, '--detect_height', str(DETECT_HEIGHT),
               '--upsample', str(UPSAMPLE), '--deadline', str(DEADLINE)]
        if LIMIT:
            cmd += ['--limit', str(LIMIT)]
        if PREVIOUS:
            cmd += ['--skip_dirs', *PREVIOUS]
        subprocess.run(cmd, check=True)
        if time.time() > DEADLINE:
            print('time budget used up'); break
    print(f'extraction time {(time.time() - t0) / 3600:.2f} h')
    k, n = (int(x) for x in SHARD.split('/'))
    for s in SETS:
        mine = EXPECTED_NAMES[s][k::n][:LIMIT or None]
        done = [v for v in mine if any(os.path.exists(os.path.join(d, s, v + '.npy')) for d in IN_DIRS)]
        print(f'[{s}] this half ({SHARD}): {len(done)} of {len(mine)} videos done')
    print('When both halves show everything done: set MODE = "merge", attach both outputs, save a new version.')
else:
    finish()
'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def write(name, cells):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1)
    print("wrote", name)


CELEB_MD = """
# TI2Net: __LONG__ test list -> identity vectors

Cross-dataset **test** data only. Nothing here is used for training.

**Inputs to attach:** your __LONG__ dataset (it must contain `Celeb-real`, `Celeb-synthesis`, `YouTube-real` and
`List_of_testing_videos.txt`) and your `ti2net-assets`. Internet ON. Accelerator: GPU T4.

**Run:** Save Version -> Save & Run All (Commit). Expected time: about __TIME__.

**Output:** folder `__DATASET__` with `real_ids.npy, real_lens.npy, real_names.txt, fake_ids.npy, fake_lens.npy,
fake_names.txt`, plus `check_report.txt` and `logs/`. Only the __EXPECTED__ videos of the official test list are processed.

If the session stops before it is finished: attach its output to this notebook as an input and save a new
version. Finished videos are skipped.
"""

DFD_MD = """
# TI2Net: DFD (DeepFakeDetection) -> identity vectors

Cross-dataset **test** data only. Nothing here is used for training.

**Inputs to attach:** your DFD dataset (363 real videos named like `01__exit_phone_room.mp4` and 3,068 fake videos
named like `01_02__exit_phone_room__YVGY8LOK.mp4`) and your `ti2net-assets`. Internet ON. Accelerator: GPU T4.

**Step 1, extract (two sessions at once):** in the second cell keep `MODE = 'extract'`. Save one version with
`SHARD = '0/2'`, change it to `'1/2'`, save again. Each half may need more than one 12-hour session: if a session
ends before its half is done, attach its output to this notebook as an input and save a new version with the
same `SHARD`. Finished videos are skipped. The last lines of the log say how many videos of the half are done.

**Step 2, merge:** attach the outputs of **all** extraction versions as inputs, set `MODE = 'merge'`,
Accelerator None, save a new version. Output: folder `DFD_c23` with the six merged files (about 10 GB),
`check_report.txt` and `logs/`.
"""


def celeb(nb_name, dataset, expected, long, t):
    def fill(s):
        return (s.replace("__DATASET__", dataset).replace("__EXPECTED__", str(expected))
                .replace("__LONG__", long).replace("__TIME__", t))
    write(nb_name, [md(fill(CELEB_MD)), code(COMMON), code(fill(CELEB_SETUP)), code(script_cell("extract_ids.py")),
                    code(script_cell("merge_ids.py")), code(DLIB), code(FINISH), code(fill(CELEB_RUN))])


if __name__ == "__main__":
    celeb("extract_celebdf_v1.ipynb", "CDF1_test", 100, "Celeb-DF v1", "20-30 minutes")
    celeb("extract_celebdf_v2.ipynb", "CDF2_test", 518, "Celeb-DF v2", "1.5-2 hours")
    dlib_dfd = "if MODE == 'extract':      # the merge step does not need dlib\n" + \
        "\n".join("    " + line for line in DLIB.strip().splitlines())
    write("extract_dfd.ipynb", [md(DFD_MD), code(COMMON), code(DFD_SETUP), code(script_cell("extract_ids.py")),
                                code(script_cell("merge_ids.py")), code(dlib_dfd), code(FINISH), code(DFD_RUN)])
