# Netflix Recommendation System

Pick a few films you like and get recommendations from a model trained on real ratings, with a reason for each one.

**[Open the live page](https://netflix-recommendation-system-kappa.vercel.app)**

![Recommendations for someone who likes Toy Story, Monsters, Inc. and Shrek](images/page.png)

## What it does

- Search about 5,800 films, up to 2023, and list the ones you like.
- Or import your history from Netflix, Letterboxd or IMDb. The file is read in your browser and never uploaded.
- Get ten suggestions. Each names the film on your list that contributed most to its score.
- Choose a genre or a period, or move the slider toward less-known films.
- Compare four methods side by side.
- See which films the same people liked.

It all runs in your browser. Your list is kept in the page's address, so you can share it.

## Does it work?

The models learned only from ratings given before 2019: 13 million likes by 172,338 people. The test is 5,000 people who joined in 2019 or later. For each one, the models saw the first half of the films that person liked and had to find the second half.

| Method | Later likes found in 10 suggestions | NDCG@10 | Suggestions from the 100 best-known films |
|---|---:|---:|---:|
| **Taste model** | 2.26 | 0.241 | 58% |
| Liked by the same people (neighbours) | 1.76 | 0.185 | 79% |
| Most popular | 1.15 | 0.125 | 100% |
| Same genres | 0.38 | 0.043 | 6% |

- The taste model beat neighbours by 0.052 to 0.060 NDCG, and popularity by 0.110 to 0.121 (95% ranges from resampling people).
- With only one liked film to go on, it does **not** beat neighbours (0.157 against 0.158). It pulls ahead from three films.
- Matching genres alone did worse than suggesting popular films.
- Moving the slider to three quarters cut suggestions from the 100 best-known films from 58% to 51%, and found as many later likes.

How much the number of people matters, with the same method and the same test:

| People learned from | Later likes found in 10 | NDCG@10 |
|---:|---:|---:|
| 600 | 1.65 | 0.175 |
| 6,000 | 1.89 | 0.203 |
| 60,000 | 2.21 | 0.235 |
| 172,338 | 2.26 | 0.241 |

A suggestion counts as a miss if the person never rated it, even if they would have liked it. Settings were chosen one year earlier, on people who joined in 2018. The live page then trains on everyone.

## How the taste model works

It is [EASE](https://arxiv.org/abs/1905.03375) (Steck, 2019). Each film is predicted from all the others by least squares, which has an exact solution, so there is no random start and no training loop. A link between two films is what liking one adds *once the other liked films are known*, so two sequels do not count twice.

A score is a plain sum over the films you like. That is why it works for a new visitor without retraining, and why "because you like" names the film that really added most. While your list is short, some of the simpler neighbour links are mixed in, which helped people who gave one to five films.

The page keeps the strongest 60 links for each film, stored as whole numbers.

## Run it

Open `docs/index.html` in a browser. Nothing needs installing.

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests -t . -v   # needs Google Chrome and Python 3.12+
python evaluate.py --save                      # downloads 239 MB, then repeats the test above in about 3 minutes
python generate_site_data.py                   # train on everyone and rebuild docs/data.js
```

| Path | Contents |
|---|---|
| `film_model.py` | The four methods, in numpy |
| `fetch_ratings.py` | Downloads the ratings and checks they arrived intact |
| `evaluate.py` | The test, and how settings were chosen |
| `docs/` | The page. `recommender.js` repeats the methods, and a test checks it matches Python |
| `tests/` | Quick tests for every push. `check_published.py` repeats the full results and is started by hand |
| `notebooks/` | The original [Netflix Prize study](notebooks/README.md), trained on 47 million ratings |
| `reference/` | Small programs for scoring Netflix-style rating files |
| `report/`, `presentation/` | The original study's report and slides |

## Data and limits

The page does not use Netflix data. It uses [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/), a research dataset from GroupLens at the University of Minnesota with 32 million ratings by 200,948 people from 1995 to October 2023. The ratings are downloaded, not stored here. The film links in `docs/data.js` are made from them and carry the same conditions: no commercial use without permission, and no endorsement by GroupLens. The tests use the small [ml-latest-small](data/ml-latest-small/README.txt) dataset, which is included under the same conditions.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872

- MovieLens members rate films for fun and are not typical viewers, so the scores may not carry over to other people.
- Films released after 2023 are missing, as are films with fewer than 200 likes and all TV series.
- Imported titles are matched by name. When two films share a title and the file has no year, the better-known one is chosen.
- The model still leans toward well-known films unless you move the slider.
