"""Small, reproducible reference recommender; not the original MF model."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from math import log2, sqrt
import csv
import json
import argparse

@dataclass(frozen=True)
class Rating:
    user: str
    movie: str
    rating: float
    date: str

def load_ratings(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = []
        for r in csv.DictReader(f):
            score = float(r['Rating'])
            if not 1 <= score <= 5:
                raise ValueError('Rating outside 1–5')
            date = datetime.fromisoformat(r['Date']).date().isoformat()
            rows.append(Rating(str(r['UserID']), str(r['MovieID']), score, date))
        return rows

def chronological_split(rows, fraction=.8):
    if not 0 < fraction < 1:
        raise ValueError('fraction must be between zero and one')
    dates = sorted({r.date for r in rows})
    if len(dates) < 2:
        raise ValueError('At least two distinct dates required')
    cutoff = dates[min(len(dates)-1, max(1, int(len(dates)*fraction)))]
    return [r for r in rows if r.date < cutoff], [r for r in rows if r.date >= cutoff], cutoff

class Recommender:
    def __init__(self, rows, genres=None):
        if not rows:
            raise ValueError('Training data is empty')
        self.genres = genres or {}
        self.items = defaultdict(list)
        self.users = defaultdict(dict)
        self.mean = sum(r.rating for r in rows)/len(rows)
        for r in sorted(rows, key=lambda r:r.date):
            self.items[r.movie].append(r.rating)
            self.users[r.user][r.movie] = r.rating
    def popularity(self, movie):
        scores = self.items.get(movie, [])
        return (sum(scores)+10*self.mean)/(len(scores)+10)
    def predict(self, user, movie, mode='hybrid'):
        if mode == 'popularity':
            return self.popularity(movie)
        if mode == 'global':
            return self.mean
        if mode != 'hybrid':
            raise ValueError('Unknown model')
        seen = self.users.get(user, {})
        bias = sum(v-self.popularity(m) for m,v in seen.items())/(len(seen)+5)
        preferences = defaultdict(list)
        for m,v in seen.items():
            for g in self.genres.get(m, ()):
                preferences[g].append(v-self.popularity(m))
        offsets = [sum(preferences[g])/(len(preferences[g])+3) for g in self.genres.get(movie, ()) if g in preferences]
        content = sum(offsets)/len(offsets) if offsets else 0
        return max(1., min(5., self.popularity(movie)+bias+content))
    def recommend(self, user, k=10, mode='hybrid'):
        if k < 1:
            raise ValueError('k must be positive')
        candidates = set(self.items)|set(self.genres)
        candidates -= self.users.get(user, {}).keys()
        return sorted(candidates, key=lambda m:(-self.predict(user,m,mode),m))[:k]

def ranking_metrics(predicted, relevant, k):
    ranked = predicted[:k]
    hits = [int(m in relevant) for m in ranked]
    count = sum(hits)
    ap = sum(sum(hits[:i+1])/(i+1) for i,h in enumerate(hits) if h)
    ideal = sum(1/log2(i+2) for i in range(min(k,len(relevant))))
    return {'precision':count/k, 'recall':count/len(relevant) if relevant else 0.,
            'map':ap/min(k,len(relevant)) if relevant else 0.,
            'ndcg':sum(h/log2(i+2) for i,h in enumerate(hits))/ideal if ideal else 0.}

def evaluate(rows, genres=None, k=10, max_users=200):
    train,test,cutoff = chronological_split(rows)
    model = Recommender(train,genres)
    relevant = defaultdict(set)
    for r in test:
        if r.rating >= 4 and r.movie not in model.users.get(r.user, {}):
            relevant[r.user].add(r.movie)
    users = sorted(relevant)[:max_users]
    results = {}
    for mode in ('global','popularity','hybrid'):
        rmse = sqrt(sum((model.predict(r.user,r.movie,mode)-r.rating)**2 for r in test)/len(test))
        metrics = Counter()
        coverage = set()
        for user in users:
            preds = model.recommend(user,k,mode)
            metrics.update(ranking_metrics(preds,relevant[user],k))
            coverage.update(preds)
        results[mode] = {'rmse':rmse, **{m:metrics[m]/len(users) if users else None for m in ('precision','recall','map','ndcg')},
                         'coverage':len(coverage)/len(set(model.items)|set(model.genres))}
    return {'cutoff':cutoff,'train_ratings':len(train),'test_ratings':len(test),'ranking_users':len(users),'k':k,'models':results}

def load_genres(path):
    if path is None:
        return {}
    with open(path,newline='',encoding='utf-8-sig') as f:
        return {r['MovieID']:tuple(g.strip() for g in r.get('Genres','').split('|') if g.strip()) for r in csv.DictReader(f)}

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ratings_csv')
    p.add_argument('--movies-csv',help='MovieID,Genres (pipe-separated)')
    p.add_argument('--k',type=int,default=10)
    p.add_argument('--max-users',type=int,default=200)
    a=p.parse_args()
    if a.k<1 or a.max_users<1: p.error('k and max-users must be positive')
    print(json.dumps(evaluate(load_ratings(a.ratings_csv),load_genres(a.movies_csv),a.k,a.max_users),indent=2))
