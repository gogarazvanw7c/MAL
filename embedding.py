"""Explore local feature neighbourhoods without changing any fitted model."""
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from data import SEED, OUT, NAMES
from train import arrays
from models import setup, extract

def purity(z,y):
    # A query without X excludes the point itself.
    ix = NearestNeighbors(n_neighbors=10).fit(z).kneighbors(return_distance=False)
    return (y[:,None] == y[ix]).mean()

def embedding():
    setup()
    audit = pd.read_csv(OUT/'audit.csv')
    val = audit[audit.split=='validation']
    sample = val.groupby('label',sort=True).sample(n=200,random_state=SEED).reset_index(drop=True)
    pixels, y = arrays(sample)
    y = y.numpy()
    raw = extract('transfer',pixels,torch.arange(len(pixels)))
    with threadpool_limits(limits=1):
        z = normalize(raw,norm='l2')
        tsne = TSNE(n_components=2,perplexity=30,init='pca',learning_rate='auto',
                    max_iter=1000,random_state=SEED,method='barnes_hut',angle=.5)
        coords = tsne.fit_transform(z)
        quality = dict(purity_512=purity(z,y),purity_2=purity(coords,y),
                       trustworthiness=trustworthiness(z,coords,n_neighbors=10))
    table=sample[['file','label']].copy()
    table[['x','y']]=coords
    table.to_csv(OUT/'tsne.csv',index=False)
    pd.DataFrame([quality]).to_csv(OUT/'neighbourhood.csv',index=False)
    print(quality)

if __name__ == '__main__':
    embedding()
