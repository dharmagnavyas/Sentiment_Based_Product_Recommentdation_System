# Ebuss Sentiment-Based Product Recommendation System (Capstone)

This project builds a **sentiment-aware product recommender** for a e-commerce company called **Ebuss**.

It follows the capstone problem statement end-to-end:

- **Task 1–4:** Sentiment analysis model on product reviews (text classification)
- **Task 5:** Build and evaluate **User-based** and **Item-based** collaborative filtering recommenders
- **Task 6:** Recommend **Top 20** products for a given existing username
- **Task 7:** Improve recommendations using sentiment → return **Top 5** products with highest positive sentiment %
- **Task 8:** Deploy using **Flask** with a simple UI (username input → 5 recommendations)

---

## 1) Dataset

The project uses the provided reviews dataset (subset inspired by a Kaggle dataset) containing:
- ~30,000 reviews
- 200+ products
- 20,000+ users

Key columns used:
- `reviews_username` (user identifier)
- `id` (product identifier)
- `name` (product name)
- `reviews_rating` (rating)
- `reviews_title` (optional)
- `reviews_text` (review body)

> **Important constraint (as per problem statement):**  
> No new users or products are assumed during training or prediction. The app works only for usernames already present in the dataset.

---

## 2) Approach

### A) Sentiment Model (Task 1–4)
1. **EDA + Cleaning**
   - remove invalid rows
   - handle missing values
   - normalize datatypes

2. **Label creation**
   - sentiment label is created using rating:
     - rating >= 4 → Positive (1)
     - rating < 4 → Negative (0)

3. **Text preprocessing**
   - lowercase
   - remove HTML, URLs
   - keep alphabet characters only
   - stopword removal
   - lemmatization

4. **Feature extraction**
   - TF-IDF vectorization (unigrams + bigrams)

5. **Train 3+ models**
   - Logistic Regression
   - Naive Bayes
   - Random Forest
   - XGBoost (optional but included)

6. **Model selection**
   - choose best model by **Macro F1** (imbalance-aware)
   - save final pipeline artifact for deployment

---

### B) Recommendation System (Task 5–6)
1. Create user–product interactions using average rating per `(user, product)`
2. Build:
   - User-based collaborative filtering (cosine similarity)
   - Item-based collaborative filtering (cosine similarity)
3. Evaluate both using **RMSE** on a test split
4. Select best recommender
5. Recommend **Top 20** products for a given username

---

### C) Sentiment-Boosted Recommendations (Task 7)
1. Take Top 20 recommended products for a user
2. For each product, compute:
   - `% positive reviews` using the sentiment model predictions on review text
3. Rank by:
   1) positive %
   2) predicted score (tie-breaker)
4. Return **Top 5** products

---

### D) Deployment with Flask (Task 8)
- UI accepts an **existing username**
- On submit:
  - system returns Top 5 recommendations
  - shows Product Name, Product ID, Predicted Score, Positive %, Review Count

---

## 3) Project Structure

Sentiment_Based_Product_Recommender/
│
├── app.py
├── model.py
├── requirements.txt
├── README.md
│
├── templates/
│ └── index.html
│
├── static/
│ └── style.css
│
└── artifacts/
├── final_score_matrix.joblib
├── train_ui_matrix.joblib
├── product_sentiment_summary.joblib
├── product_name_map.joblib
├── sentiment_pipeline.joblib (optional but recommended)
└── reviews_cleaned.csv (optional but recommended)

yaml
Copy code

---

## 4) Artifacts (What gets saved from Colab)

The following artifacts are generated in Colab (Task 1–7) and copied into `artifacts/` for deployment:

Required:
- `final_score_matrix.joblib` → final CF score matrix
- `train_ui_matrix.joblib` → user-item matrix used to remove already-rated items
- `product_sentiment_summary.joblib` → product-level positivity % + review count
- `product_name_map.joblib` → product_id → product_name mapping

Optional but recommended:
- `sentiment_pipeline.joblib` → final sentiment model pipeline
- `reviews_cleaned.csv` → cleaned dataset for reference & debugging

> Deployment code does not train anything.  
> It only loads these artifacts and performs inference.

---

## 5) Running locally

### Step 1 — Create venv
From project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
Step 2 — Install dependencies
bash
Copy code
pip install -r requirements.txt
Step 3 — Run Flask app
bash
Copy code
python app.py
Open:

http://127.0.0.1:5000

6) Getting valid usernames (required)
The system works only for usernames present in the dataset.

Print 50 valid usernames from reviews_cleaned.csv
If file is inside artifacts/:

bash
Copy code
python3 -c "import pandas as pd; df=pd.read_csv('artifacts/reviews_cleaned.csv'); u=df['reviews_username'].dropna().astype(str).unique()[:50]; print('\n'.join(u))"
If reviews_cleaned.csv is in root:

bash
Copy code
python3 -c "import pandas as pd; df=pd.read_csv('reviews_cleaned.csv'); u=df['reviews_username'].dropna().astype(str).unique()[:50]; print('\n'.join(u))"
Example username used during testing:

birdwoman
