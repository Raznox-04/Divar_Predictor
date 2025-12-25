from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

def build_preprocessor(numeric_cols, svd_components=20, max_features=5000, min_df=1):
    text_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=max_features, min_df=min_df)),
        ("svd", TruncatedSVD(n_components=svd_components, random_state=42)),
    ])

    return ColumnTransformer(
        transformers=[
            ("text", text_pipe, "TextAll"),
            ("num", "passthrough", numeric_cols),
        ],
        remainder="drop"
    )
