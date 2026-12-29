# Movie Genre Classifier

Live demo: https://movie-genre-classifier-fpnyexkqvgoed7o79eupbd.streamlit.app

A machine learning project that predicts the genre of a movie from its title and plot summary. The model covers 27 genres and is served through an interactive Streamlit application.

![App screenshot](screenshot.png)

## Problem

Given a movie's title and a short plot description, predict which genre it belongs to. This is a multi-class text classification problem. It is difficult for two reasons:

1. **Class imbalance.** The training data contains 13,613 drama examples but only 132 war examples.
2. **Overlapping labels.** Many genres share vocabulary (for example drama and comedy, or biography and documentary), so some errors are unavoidable.

## Dataset

- Source: movie database files published at `ftp://ftp.fu-berlin.de/pub/misc/movies/database/`
- Training set: 54,214 movies (ID, title, genre, description)
- Test set: 54,200 movies, with a separate solution file containing the true genres
- 27 genres, including drama, documentary, comedy, short, horror, thriller, action and western
- Average description length is about 102 words (median 79)

The raw data files are not included in this repository because of their size.

## Approach

1. **Cleaning:** title and description are merged, converted to lowercase, and stripped of non-letter characters.
2. **Features:** TF-IDF with unigrams and bigrams, English stop words removed, up to 200,000 features, sublinear term frequency scaling.
3. **Models compared:** Complement Naive Bayes, Linear SVM and Logistic Regression.
4. **Imbalance handling:** balanced class weights, so rare genres are not ignored.
5. **Hyperparameter tuning:** performed on a validation split taken from the training data. The test set was used only once, for the final evaluation.
6. **Metrics:** accuracy and macro F1. Macro F1 is the more informative metric here because it weights every genre equally, whereas accuracy is dominated by the largest classes.

## Results

Evaluated on the 54,200-movie test set:

| Model | Accuracy | Macro F1 | Weighted F1 | Training time (s) |
|---|---|---|---|---|
| Logistic Regression (final) | 0.6051 | 0.4278 | 0.6001 | 184.3 |
| Linear SVM | 0.5969 | 0.4101 | 0.5909 | 15.9 |
| Complement Naive Bayes | 0.5414 | 0.2239 | 0.4648 | 1.0 |

Key findings from tuning (validation split):

- Using balanced class weights raised the Linear SVM macro F1 from 0.351 to 0.400, with only a small change in raw accuracy. This shows why accuracy alone is misleading on imbalanced data.
- The Linear SVM performed best around C=1, and larger values of C reduced macro F1.
- Logistic Regression (C=10, balanced) achieved the best validation macro F1 (0.418) and was selected as the final model.
- Linear SVM trained about 12 times faster than Logistic Regression with similar results, which makes it a reasonable choice when training time matters.

## Error analysis

![Confusion matrix](confusion_matrix.png)

- The most common mistakes occur among four large genres: drama, comedy, short and documentary. For example, 1,371 dramas were predicted as comedy and 1,185 comedies as drama. These genres have heavily overlapping plot vocabulary, and "short" describes a format rather than a type of story.
- Biography and history plots are frequently predicted as documentary because their language is similar.
- Genres with distinctive vocabulary perform best: western, horror, music and game-show.
- Rare genres such as biography, history, mystery and fantasy have the lowest F1 scores.

![F1 per genre](f1_per_genre.png)

The accuracy of about 60 percent is therefore limited largely by ambiguous labels, not only by model quality.

## Application features

The Streamlit app includes seven tabs:

- **Predict:** top three genre probabilities, plus an explanation showing which words pushed the model toward its prediction
- **You vs Model:** guess the genre of real movie plots and compare your score with the model's
- **Genre Explorer:** the words and phrases most strongly associated with each genre
- **Genre Challenge:** write a plot that convinces the model it belongs to a chosen genre
- **Model Mistakes:** browse real movies the model misclassified
- **Batch:** upload a CSV with a description column and download predictions
- **Model performance:** model comparison table and evaluation charts

## Run locally

```bash
git clone https://github.com/aditikhushi81-cpu/movie-genre-classifier.git
cd movie-genre-classifier
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, activate the environment with `source venv/bin/activate`.

## Project structure

```
app.py                    Streamlit application
genre_classifier.ipynb    Full workflow: exploration, cleaning, models, tuning, evaluation
model.joblib              Trained pipeline (TF-IDF + Logistic Regression)
model_comparison.csv      Model comparison results
tuning_results.csv        Hyperparameter tuning results
sample_movies.csv         400-movie sample used by the app
requirements.txt          Dependencies for the app
*.png                     Evaluation charts
```

## Limitations

- Each movie has exactly one genre label, but real movies often belong to several genres. A multi-label formulation would fit the problem better.
- The model relies on bag-of-words features and cannot capture context or word order beyond bigrams.
- Performance on rare genres is weak, even with class weighting.
- The "Model Mistakes" and game tabs use a 400-movie sample from the test set, so their accuracy figures differ slightly from the full test results.

## Future work

- Multi-label classification
- Sentence embeddings or a fine-tuned transformer model
- Per-genre decision threshold tuning for rare classes

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit

## Author

Adity
