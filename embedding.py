"""Compare local neighbourhoods of three fixed representations on the same images."""
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from data import SEED, OUT
from train import arrays
from models import setup, extract, compact, TinyViT, batch, BATCH, DEVICE


def purity(z, y):
    # A query without X excludes the point itself.
    ix = NearestNeighbors(n_neighbors=10).fit(z).kneighbors(return_distance=False)
    return (y[:, None] == y[ix]).mean()


@torch.inference_mode()
def representations(name, pixels):
    indices = torch.arange(len(pixels))
    if name == 'transfer':
        return extract(name, pixels, indices)
    model = compact() if name == 'cnn' else TinyViT()
    model.load_state_dict(torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=True))
    if name == 'cnn':
        model = model[:-2]  # 128 pooled features before dropout and the linear head
    else:
        model.head = torch.nn.Identity()  # 64 averaged, layer-normalized token features
    model.eval().to(DEVICE)
    return torch.cat([model(batch(pixels, ix)).cpu() for ix in indices.split(BATCH)]).double().numpy()


def project(raw, y):
    with threadpool_limits(limits=1):
        z = normalize(raw, norm='l2')
        tsne = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto',
                    max_iter=1000, random_state=SEED, method='barnes_hut', angle=.5)
        coords = tsne.fit_transform(z)
        quality = dict(dimensions=z.shape[1], agreement_original=purity(z, y),
                       agreement_2d=purity(coords, y),
                       trustworthiness=trustworthiness(z, coords, n_neighbors=10))
    return coords, quality


def embedding():
    setup()
    audit = pd.read_csv(OUT / 'audit.csv')
    val = audit[audit.split == 'validation']
    sample = val.groupby('label', sort=True).sample(n=200, random_state=SEED).reset_index(drop=True)
    pixels, y = arrays(sample)
    rows = []
    for name in ('transfer', 'cnn', 'vit'):
        coords, quality = project(representations(name, pixels), y.numpy())
        table = sample[['file', 'label']].copy()
        table[['x', 'y']] = coords
        filename = 'tsne.csv' if name == 'transfer' else f'tsne_{name}.csv'
        table.to_csv(OUT / filename, index=False)
        rows.append(dict(model=name, **quality))
        if name == 'transfer':
            original = dict(purity_512=quality['agreement_original'], purity_2=quality['agreement_2d'],
                            trustworthiness=quality['trustworthiness'])
            pd.DataFrame([original]).to_csv(OUT / 'neighbourhood.csv', index=False)
        print(name, quality, flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'feature_comparison.csv', index=False)


if __name__ == '__main__':
    embedding()

