# Netflix Prize notebooks

The original study on the Netflix Prize dataset. The dataset is not included, and these notebooks have not been run again.

## Dataset

### Netflix Prize Dataset

Dataset Statistics:

| Metric       |       Value |
| ------------ | ----------: |
| Users        |     480,189 |
| Movies       |      17,770 |
| Ratings      | 100,480,507 |
| Rating Scale |         1–5 |

Additional metadata:

* Movie Title
* Release Year
* Rating Timestamps

Dataset characteristics:

* Extremely sparse user-item matrix
* Long-tail movie popularity distribution
* Large-scale collaborative filtering problem

---

## Data Processing Pipeline

The preprocessing pipeline performs:

1. Parsing raw Netflix movie files.
2. Converting records into tabular format.
3. Data type optimization for memory efficiency.
4. Integration of movie metadata.
5. User filtering and sparsity reduction.
6. Train/Validation/Test split generation.

Final filtered dataset (reported by the original notebook):

| Metric       |      Value |
| ------------ | ---------: |
| Active Users |     54,404 |
| Ratings      | 47,092,231 |
| Movies       |     17,770 |

---

## Exploratory Data Analysis

The following analyses were performed:

* User activity analysis
* Movie popularity analysis
* Rating distribution analysis
* Sparsity analysis
* Long-tail popularity analysis

Key findings:

* User activity is highly skewed.
* Movie popularity follows a long-tail distribution.
* Ratings are concentrated around 3–5 stars.
* Dataset sparsity exceeds 98%.

---

## Recommendation Models

### Baseline Models

* Global Mean
* User Mean
* Movie Mean

### Collaborative Filtering

#### User-Based Collaborative Filtering

* Cosine Similarity
* Top-50 Neighbors

#### Item-Based Collaborative Filtering

* Cosine Similarity
* Top-50 Similar Items

### Matrix Factorization (Primary Model)

Implemented using PyTorch.

Model components:

* User Embeddings
* Movie Embeddings
* User Bias
* Movie Bias
* Global Rating Bias

Training Configuration:

| Parameter      |   Value |
| -------------- | ------: |
| Latent Factors |      64 |
| Optimizer      |    Adam |
| Batch Size     | 262,144 |
| Epochs         |      15 |
| Device         |     GPU |

---

## Evaluation Methodology

### Train / Validation / Test Split

| Split      | Ratio |
| ---------- | ----: |
| Train      |   80% |
| Validation |   10% |
| Test       |   10% |

### Metrics

#### RMSE

Measures rating prediction accuracy.

#### MAP@10

Measures recommendation ranking quality.

Relevance definition:

```text
Rating >= 3.5
```

Top-10 recommendations are generated for each user and compared against relevant items in the test set.

---

## Results

### RMSE Comparison

| Model                |       RMSE |
| -------------------- | ---------: |
| Global Mean          |     1.0725 |
| Movie Mean           |     0.9976 |
| User Mean            |     0.9789 |
| User-CF              |     1.0340 |
| Item-CF              |     1.0137 |
| Matrix Factorization | **0.8048** |

An earlier version of this page gave 0.8135 for matrix factorization. The test cell in the notebook reports 0.8048. The other models were scored on different samples, so this table is not a like-for-like comparison.

### Recommendation Metrics

| Metric   |       Value |
| -------- | ----------: |
| MAP@10   | **0.04965** |
| Coverage |   **9.45%** |

---

## Example Recommendations

### User History

* Streets of Fire
* Amadeus
* Dangerous Liaisons
* Moonlighting: The Pilot
* The Ninth Gate

### Recommended Movies

* Independence Day
* The Silence of the Lambs
* Pretty Woman
* The Lord of the Rings: The Fellowship of the Ring
* The Green Mile

---

## Key Findings

* Matrix Factorization had the lowest error, though the models were not scored on the same samples.
* Latent factor models effectively captured user preferences.
* Recommendation quality improved substantially over baseline approaches.
* The system successfully generated personalized Top-K movie recommendations.
* Popularity bias remains a challenge due to the long-tail nature of the dataset.

---

## Running the notebooks

Install `notebooks/requirements.txt`, download the Netflix Prize dataset, then run `Dataset_Preparation.ipynb` followed by `Recommendation_System_Development.ipynb`. Training used a GPU.

## Trainable matrix-factorization reference benchmark

Two small programs in `reference/` accept Netflix-style rating files. Run the seeded CPU implementation on a manageable four-column rating dataset (CSV columns `UserID,MovieID,Rating,Date`, optional genre file). This compares global, popularity, hybrid and bias-aware low-rank matrix factorization on **identical** chronological holdout and candidate/ranking procedure.

```bash
python reference/matrix_factorization.py ratings.csv --movies-csv movies.csv --factors 8 --epochs 12 --k 10 --max-users 200
```

Optional `--checkpoint /private/path/model.json` saves a new private JSON checkpoint without overwriting a file. `MatrixFactorization.load(path)` restores the model for inference. Checkpoints include user identifiers and learned factors: do not publish real-user checkpoints or use untrusted checkpoints. Tests cover deterministic initialization, checkpoint roundtrip, unseen user/item behavior and common holdout. The original full Netflix model has not been retrained or evaluated by this update; the new procedure is designed for controlled manageable subsets.
