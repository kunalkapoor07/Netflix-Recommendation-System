# Netflix Recommendation System

Pick a few films you like and get recommendations from a model trained on real ratings, with a reason for each one.

**[Open the live page](https://kunalkapoor07.github.io/Netflix-Recommendation-System/)**

![Recommendations for someone who likes Toy Story, Monsters, Inc. and Shrek](images/page.png)

## What it does

- Search about 2,000 films and list the ones you like.
- Get ten suggestions. Each names the film on your list that contributed most to its score.
- Choose a genre, or move the slider toward less-known films.
- Compare four methods side by side.
- See which films the same people liked.

It all runs in your browser. Your list is kept in the page's address, so you can share it.

## Does it work?

The models learned from the earliest 487 people. For each of 122 later people, they saw the first half of the films that person liked and had to find the second half.

| Method | Later likes found in 10 suggestions | NDCG@10 | Suggestions from the 100 best-known films |
|---|---:|---:|---:|
| **Taste model** (matrix factorisation) | 1.59 | 0.166 | 85% |
| Liked by the same people (neighbours) | 1.43 | 0.150 | 70% |
| Most popular | 0.98 | 0.113 | 100% |
| Same genres | 0.55 | 0.059 | 12% |

- The taste model clearly beat popularity. Its NDCG was higher by 0.023 to 0.085 (95% range from resampling people).
- It did **not** clearly beat the neighbours method. That range runs from -0.011 to 0.044.
- Matching genres alone did worse than suggesting popular films.
- Moving the slider to three quarters cut suggestions from the 100 best-known films from 85% to 62%, and still found 1.55 later likes in 10.

A suggestion counts as a miss if the person never rated it, even if they would have liked it. Settings were chosen on the training people only. The live page then trains on everyone.

## Run it

Open `docs/index.html` in a browser. Nothing needs installing.

```bash
pip install -r requirements-dev.txt
python evaluate.py                         # repeat the test above
python generate_site_data.py               # train and rebuild docs/data.js
python -m unittest discover -s tests -v    # needs Google Chrome and Python 3.12+
```

| Path | Contents |
|---|---|
| `film_model.py` | The four methods, in numpy |
| `evaluate.py` | The test, and how settings were chosen |
| `docs/` | The page. `recommender.js` repeats the methods, and a test checks it matches Python |
| `notebooks/` | The original [Netflix Prize study](notebooks/README.md), trained on 47 million ratings |
| `reference/` | Small programs for scoring Netflix-style rating files |
| `report/`, `presentation/` | The original study's report and slides |

## Data and limits

The page does not use Netflix data. It uses [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/), a research dataset from GroupLens at the University of Minnesota with 100,836 ratings by 610 people from 1996 to 2018. It is included in `data/ml-latest-small/` under its own [licence](data/ml-latest-small/README.txt), which also covers `docs/data.js`: no commercial use without permission, and no endorsement by GroupLens.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872

- 610 people is a small group, and GroupLens describes this file as a development dataset, so treat the results as a demonstration.
- Films released after 2018 are missing, as are films with fewer than five likes.
- The model mostly suggests well-known films unless you move the slider.
