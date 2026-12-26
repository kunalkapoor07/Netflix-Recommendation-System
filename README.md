# Recommendation Systems for Personalized Content Discovery

A large-scale movie recommendation system built using the Netflix Prize Dataset. This project compares traditional collaborative filtering methods with Matrix Factorization and evaluates recommendation quality using both rating prediction and ranking metrics.

---

## Project Overview

The objective of this project is to:

* Learn user preferences from historical movie ratings.
* Predict ratings for unseen movies.
* Generate personalized Top-K movie recommendations.
* Compare multiple recommendation approaches.
* Evaluate recommendation quality using RMSE and MAP@10.

The project was developed as part of an academic recommendation systems challenge using the Netflix Prize Dataset.

---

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

## Repository Structure

```text
Netflix-Recommendation-System/
│
├── Dataset_Preparation.ipynb
├── Recommendation_System_Development.ipynb
│
├── report/
│   └── Technical_Report.pdf
│
├── presentation/
│   └── Presentation.pdf
│
├── requirements.txt
└── README.md
```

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
| Matrix Factorization | **0.8135** |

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

* Matrix Factorization significantly outperformed neighborhood-based methods.
* Latent factor models effectively captured user preferences.
* Recommendation quality improved substantially over baseline approaches.
* The system successfully generated personalized Top-K movie recommendations.
* Popularity bias remains a challenge due to the long-tail nature of the dataset.

---

## Reproducing Results

### 1. Clone Repository

```bash
git clone https://github.com/kunalkapoor07/Netflix-Recommendation-System.git
cd Netflix-Recommendation-System
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Data Preparation

Execute:

```text
Dataset_Preparation.ipynb
```

This notebook:

* Parses raw Netflix files
* Creates processed datasets
* Performs train/validation/test splitting

### 4. Run Model Development Notebook

Execute:

```text
Recommendation_System_Development.ipynb
```

This notebook performs:

* EDA
* Baseline Modeling
* User-Based Collaborative Filtering
* Item-Based Collaborative Filtering
* Matrix Factorization Training
* Evaluation
* Recommendation Generation

---

## Future Improvements

* Hybrid Recommendation Systems
* Cold-Start User Handling
* Content-Based Features
* Ranking-Aware Optimization
* Diversity-Aware Recommendations

---

## Reference hybrid demo and comparable evaluation

This is a separate, lightweight implementation, not the existing PyTorch model. It combines smoothed popularity, user-rating bias, and optional genre preference signals; unseen users fall back to popularity. The web demo uses **fictional titles and ratings** and runs locally without model credentials.

```bash
pip install -r requirements-demo.txt
streamlit run app.py
python -m unittest discover -s tests -v
```

Evaluate the reference global, popularity and hybrid models on the **same chronological holdout**:

```bash
python recommender.py ratings.csv --movies-csv movies.csv --k 10 --max-users 200
```

Input ratings CSV: `UserID,MovieID,Rating,Date` (ISO dates, ratings 1–5). Optional movies CSV: `MovieID,Genres` (pipe-separated genre names). Only use catalogue metadata available at the training cutoff. The reference evaluator groups dates globally (no same-day overlap), computes RMSE on all test ratings, and computes ranking metrics over the first explicitly bounded set of relevant users, excluding already-rated movies. It reports precision, recall, MAP, NDCG, and coverage. This simple in-memory implementation is intended for manageable evaluation subsets, not the full 100M-row corpus without additional streaming/indexing work. The original notebook uses different validation sample sizes, so its historical RMSE table is not a controlled benchmark; the notebook reports test RMSE 0.8048. No new full-dataset performance claim is made.

## Browser-based interactive demo

[Open GitHub Pages demo (after Pages publication)](https://kunalkapoor07.github.io/Netflix-Recommendation-System/). No account or external provider required. Open `docs/index.html` directly for an offline copy, or serve `docs/` with `python -m http.server --directory docs 8000`.

The browser demo implements the reference hybrid, popularity and global baselines on fictional data, lets visitors select titles and switch scoring approaches, and excludes previously selected titles. It does not expose the original trained Netflix model.

## Trainable matrix-factorization reference benchmark

Run the seeded CPU implementation on a manageable four-column rating dataset (CSV columns `UserID,MovieID,Rating,Date`, optional genre file). This compares global, popularity, hybrid and bias-aware low-rank matrix factorization on **identical** chronological holdout and candidate/ranking procedure.

```bash
python matrix_factorization.py ratings.csv --movies-csv movies.csv --factors 8 --epochs 12 --k 10 --max-users 200
```

Optional `--checkpoint /private/path/model.json` saves a new private JSON checkpoint without overwriting a file. `MatrixFactorization.load(path)` restores the model for inference. Checkpoints include user identifiers and learned factors: do not publish real-user checkpoints or use untrusted checkpoints. Tests cover deterministic initialization, checkpoint roundtrip, unseen user/item behavior and common holdout. The original full Netflix model has not been retrained or evaluated by this update; the new procedure is designed for controlled manageable subsets.
