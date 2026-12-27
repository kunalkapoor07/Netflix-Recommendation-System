"""Reproducible small-subset bias-aware matrix factorization and benchmark.

The original large-scale PyTorch notebook is unchanged. This implementation
is for auditable CPU experiments on manageable input CSV files.
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from recommender import Recommender, chronological_split, load_ratings, load_genres, ranking_metrics

class MatrixFactorization:
    def __init__(self, rows, factors=8, epochs=12, seed=42, lr=.025, reg=.03):
        if not rows or factors<1 or epochs<1 or lr<=0 or reg<0:
            raise ValueError('Invalid training data or parameters')
        self.mean=sum(r.rating for r in rows)/len(rows)
        self.users={u:0. for u in sorted({r.user for r in rows})}
        self.items={m:0. for m in sorted({r.movie for r in rows})}
        rng=random.Random(seed)
        self.p={u:[rng.uniform(-.05,.05) for _ in range(factors)] for u in self.users}
        self.q={m:[rng.uniform(-.05,.05) for _ in range(factors)] for m in self.items}
        schedule=list(rows)
        for _ in range(epochs):
            rng.shuffle(schedule)
            for row in schedule:
                u,m=row.user,row.movie
                e=row.rating-self._raw(u,m)
                self.users[u]+=lr*(e-reg*self.users[u])
                self.items[m]+=lr*(e-reg*self.items[m])
                for i in range(factors):
                    pu,qi=self.p[u][i],self.q[m][i]
                    self.p[u][i]+=lr*(e*qi-reg*pu)
                    self.q[m][i]+=lr*(e*pu-reg*qi)
    def _raw(self,user,movie):
        p,q=self.p.get(user,[]),self.q.get(movie,[])
        return self.mean+self.users.get(user,0.)+self.items.get(movie,0.)+sum(a*b for a,b in zip(p,q))
    def predict(self,user,movie):
        return min(5.,max(1.,self._raw(user,movie)))
    def save(self,path):
        # Learned identifiers and factors may encode user behavior: keep private.
        payload={'format':1,'mean':self.mean,'users':self.users,'items':self.items,'p':self.p,'q':self.q}
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        try:
            with os.fdopen(fd,'w',encoding='utf-8') as handle:
                json.dump(payload,handle,allow_nan=False)
        except BaseException:
            Path(path).unlink(missing_ok=True)
            raise
    @classmethod
    def load(cls,path):
        with open(path,encoding='utf-8') as handle: payload=json.load(handle)
        if payload.get('format')!=1:raise ValueError('Unknown checkpoint format')
        obj=cls.__new__(cls)
        for field in ('mean','users','items','p','q'):setattr(obj,field,payload[field])
        return obj

def compare(rows, genres=None, k=10, max_users=200, factors=8, epochs=12, seed=42):
    if k<1 or max_users<1: raise ValueError('k and max_users must be positive')
    train,test,cutoff=chronological_split(rows)
    reference=Recommender(train,genres)
    mf=MatrixFactorization(train,factors=factors,epochs=epochs,seed=seed)
    relevant=defaultdict(set)
    for r in test:
        if r.rating>=4 and r.movie not in reference.users.get(r.user,{}):
            relevant[r.user].add(r.movie)
    users=sorted(relevant)[:max_users]
    # All models consider the same catalogue known from training and optional metadata.
    catalogue=set(reference.items)|set(reference.genres)
    models={'global':lambda u,m:reference.predict(u,m,'global'),
            'popularity':lambda u,m:reference.predict(u,m,'popularity'),
            'hybrid':lambda u,m:reference.predict(u,m,'hybrid'),'matrix_factorization':mf.predict}
    evaluated={}
    for name,predict in models.items():
        rmse=sqrt(sum((predict(r.user,r.movie)-r.rating)**2 for r in test)/len(test))
        metrics=Counter();covered=set()
        for u in users:
            candidates=catalogue-reference.users.get(u,{}).keys()
            recommended=sorted(candidates,key=lambda m:(-predict(u,m),m))[:k]
            metrics.update(ranking_metrics(recommended,relevant[u],k))
            covered.update(recommended)
        evaluated[name]={'rmse':rmse,**{m:metrics[m]/len(users) if users else None for m in ('precision','recall','map','ndcg')},'coverage':len(covered)/len(catalogue)}
    return {'cutoff':cutoff,'train_ratings':len(train),'test_ratings':len(test),'ranking_users':len(users),'k':k,'seed':seed,'epochs':epochs,'factors':factors,'models':evaluated},mf

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ratings_csv',type=Path)
    p.add_argument('--movies-csv')
    p.add_argument('--factors',type=int,default=8)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--k',type=int,default=10)
    p.add_argument('--max-users',type=int,default=200)
    p.add_argument('--checkpoint',type=Path,help='Optional private path; never commit a checkpoint containing real users')
    a=p.parse_args()
    report,model=compare(load_ratings(a.ratings_csv),load_genres(a.movies_csv),a.k,a.max_users,a.factors,a.epochs,a.seed)
    if a.checkpoint:model.save(a.checkpoint)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
