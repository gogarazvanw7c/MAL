"""Reproduce the audited split from the Intel archive."""
import os
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

NAMES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
SEED, SIZE = 36, 96
OUT = Path(__file__).resolve().parent / 'results'
def locate_data():
    if os.getenv('SCENE_DATA'):
        return Path(os.environ['SCENE_DATA'])
    inputs = Path('/kaggle/input')
    if inputs.is_dir():
        for path in [inputs/'intel-image-classification',
                     inputs/'datasets'/'puneet6060'/'intel-image-classification']:
            if (path/'seg_train').is_dir() and (path/'seg_test').is_dir():
                return path
        for path in inputs.glob('**/seg_train'):
            if (path.parent/'seg_test').is_dir():
                return path.parent
        try:
            import kagglehub
            return Path(kagglehub.dataset_download('puneet6060/intel-image-classification'))
        except Exception as exc:
            print('Kaggle mount unavailable. Trying the verified public archive.',type(exc).__name__)
        return Path('/kaggle/temp/intel-scene-data')
    return Path('data')

DIGEST = '3921405607c3e9d67a3459b6c629894c3a723aa1647f9310b6793da306e89337'
ROOT = locate_data()
OUT.mkdir(exist_ok=True)

def get_data():
    """Download only the reference archive, verify it, and extract to a fresh folder."""
    import urllib.request
    import zipfile
    if (ROOT / 'seg_train').is_dir() and (ROOT / 'seg_test').is_dir():
        return
    if (ROOT / 'seg_train').exists() or (ROOT / 'seg_test').exists():
        raise ValueError('Incomplete Intel data. Set SCENE_DATA to the parent of both labelled folders.')
    ROOT.mkdir(exist_ok=True, parents=True)
    package = ROOT / 'intel.zip'
    candidate = package if package.exists() else package.with_suffix('.part')
    if candidate != package:
        url = 'https://api.kaggle.com/v1/datasets/download/puneet6060/intel-image-classification'
        urllib.request.urlretrieve(url, candidate)
    with candidate.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != DIGEST:
            raise ValueError('Unexpected archive. See manual data instructions in README.md.')
    if candidate != package:
        candidate.replace(package)
    with zipfile.ZipFile(package) as z:
        z.extractall(ROOT)

def audit():
    """The test set has priority. Drop training copies and ambiguous training groups."""
    get_data()
    rows = []
    for split in ('seg_train', 'seg_test'):
        for path in sorted((ROOT / split).rglob('*.jpg')):
            if path.parent.name not in NAMES:
                raise ValueError(path)
            with Image.open(path) as src:
                im = src.convert('RGB')
                digest = hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                rows.append([path.relative_to(ROOT).as_posix(), path.parent.name,
                             split, im.width, im.height, digest])
    df = pd.DataFrame(rows, columns=['file','label','source','width','height','rgb_hash'])
    assert df.source.value_counts().to_dict() == {'seg_train':14034,'seg_test':3000}
    test = df.source.eq('seg_test')
    pool = df.loc[~test].copy()
    df['split'] = 'test'
    overlap = pool.rgb_hash.isin(df.loc[test,'rgb_hash'])
    conflict = pool.groupby('rgb_hash').label.transform('nunique')>1
    duplicate = pool.rgb_hash.duplicated()
    pool['split'] = np.select([overlap,conflict,duplicate],
                              ['train_copy_of_test','train_conflict','train_duplicate'],
                              default='train')
    keep = pool[pool.split.eq('train')]
    _, val = train_test_split(keep.index, stratify=keep.label, test_size=0.2, random_state=SEED)
    pool.loc[val,'split'] = 'validation'
    df.loc[pool.index,'split'] = pool.split
    df.to_csv(OUT/'audit.csv',index=False)
    used = df[df.split.isin(['train','validation','test'])].copy().reset_index(drop=True)
    assert used.groupby('rgb_hash').split.nunique().max() == 1
    assert used.groupby('split').label.nunique().min() == 6
    print(pd.crosstab(df.label,df.split,margins=True).to_string())
    print('Repeated test rows:',df.loc[test,'rgb_hash'].duplicated().sum())
    print('Different from 150 x 150:',sum((df.width!=150)|(df.height!=150)))
    print('Unlabelled files excluded:',len(list((ROOT/'seg_pred').rglob('*.jpg'))))
    return used

def load_pixels(df):
    pixels = np.empty((len(df), SIZE, SIZE, 3), dtype=np.uint8)
    for i, path in enumerate(df.file):
        with Image.open(ROOT / path) as im:
            pixels[i] = im.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BILINEAR)
    return pixels

if __name__ == '__main__':
    audit()