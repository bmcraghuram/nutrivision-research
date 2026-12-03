"""Training-only single-layer geometry baselines; all scores increase toward ID."""
import numpy as np
from scipy.special import softmax, logsumexp
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score, roc_auc_score

METHODS = ('confidence', 'inverse_entropy', 'energy', 'embedding_distance', 'mahalanobis', 'nearest_neighbor')


def unit(features):
    x=np.asarray(features,dtype=np.float64)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def fit_geometry(features, labels, dimensions=64, k=10):
    x=unit(features);y=np.asarray(labels)
    if np.any(y<0) or set(y)!=set(range(10)):raise ValueError('Geometry requires training known classes only')
    pca=PCA(n_components=min(dimensions,x.shape[1],len(x)-1),svd_solver='randomized',random_state=20261204)
    projected=pca.fit_transform(x)
    means=np.stack([projected[y==i].mean(0) for i in range(10)])
    residual=projected-means[y]
    covariance=LedoitWolf(assume_centered=True).fit(residual)
    return dict(pca_mean=pca.mean_,pca_components=pca.components_,means=means,precision=covariance.precision_,
                prototypes=unit(np.stack([x[y==i].mean(0) for i in range(10)])),references=x.astype('float32'),k=np.array(k))


def geometry_scores(features, geometry, methods=None):
    requested=set(('embedding_distance','mahalanobis','nearest_neighbor') if methods is None else methods)
    if not requested.issubset({'embedding_distance','mahalanobis','nearest_neighbor'}):raise ValueError('Unknown geometry score')
    x=unit(features);result={}
    if 'embedding_distance' in requested:result['embedding_distance']=np.max(x@geometry['prototypes'].T,axis=1)
    if 'mahalanobis' in requested:
        projected=(x-geometry['pca_mean'])@geometry['pca_components'].T;delta=projected[:,None,:]-geometry['means'][None,:,:]
        mahal=np.einsum('ncd,df,ncf->nc',delta,geometry['precision'],delta,optimize=True)
        result['mahalanobis']=-np.maximum(mahal,0).min(1)
    if 'nearest_neighbor' in requested:
        nearest=[];references=geometry['references'];k=int(geometry['k'])
        for start in range(0,len(x),256):
            similarity=x[start:start+256].astype('float32')@references.T
            nearest.extend(np.partition(similarity,-k,axis=1)[:,-k].astype(float))
        result['nearest_neighbor']=np.asarray(nearest)
    return result


def classifier_scores(logits, temperature):
    z=np.asarray(logits,dtype=np.float64);p=softmax(z/temperature,axis=1)
    return dict(confidence=p.max(1),inverse_entropy=1+(p*np.log(np.clip(p,1e-300,1))).sum(1)/np.log(p.shape[1]),
                energy=logsumexp(z,axis=1))


def threshold(scores, coverage=.8):
    score=np.asarray(scores)
    if not len(score) or not np.isfinite(score).all():raise ValueError('Invalid calibration scores')
    return float(np.sort(score)[len(score)-int(np.ceil(coverage*len(score)))])


def metrics(logits, labels, temperature, scores, cutoff):
    z=np.asarray(logits,dtype=np.float64);y=np.asarray(labels);known=y>=0
    prediction=z.argmax(1);p=softmax(z/temperature,axis=1);accept=np.asarray(scores)>=cutoff;ka=known&accept
    confidence=p[known].max(1);correct=prediction[known]==y[known]
    bins=np.minimum((confidence*15).astype(int),14)
    return dict(n_known=int(known.sum()),n_unknown=int((~known).sum()),accuracy=float(correct.mean()),
                macro_f1=float(f1_score(y[known],prediction[known],labels=range(10),average='macro',zero_division=0)),
                nll=float(np.mean(logsumexp(z[known]/temperature,axis=1)-z[known,y[known]]/temperature)),
                brier=float(np.mean(np.sum((p[known]-np.eye(10)[y[known]])**2,axis=1))),
                ece=float(sum(np.mean(bins==i)*abs(correct[bins==i].mean()-confidence[bins==i].mean()) for i in range(15) if np.any(bins==i))),
                known_coverage=float(accept[known].mean()),accepted_known_error=float((prediction[ka]!=y[ka]).mean()) if ka.any() else None,
                unknown_acceptance=float(accept[~known].mean()) if (~known).any() else None,
                ood_auroc=float(roc_auc_score(known,scores)) if (~known).any() else None)
