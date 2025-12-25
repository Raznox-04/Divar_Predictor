import os
import joblib
import numpy as np

ARTIFACTS_DIR = "/home/sadra/Desktop/Divar_Predictor/app/artificates"
PREPROCESSOR_PATH = os.path.join(ARTIFACTS_DIR, "preprocessor.pkl")

def main(top_n=12, max_components=None):
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    text_pipe = preprocessor.named_transformers_["text"]
    tfidf = text_pipe.named_steps["tfidf"]
    svd = text_pipe.named_steps["svd"]

    try:
        vocab = tfidf.get_feature_names_out()
    except Exception:
        vocab = np.array(list(tfidf.vocabulary_.keys()))

    comps = svd.components_
    n_comp = comps.shape[0]

    if max_components is not None:
        n_comp = min(n_comp, max_components)

    for i in range(n_comp):
        vec = comps[i]

        pos_idx = np.argsort(vec)[-top_n:][::-1]
        neg_idx = np.argsort(vec)[:top_n]

        pos_terms = [f"{vocab[j]}({vec[j]:+.3f})" for j in pos_idx]
        neg_terms = [f"{vocab[j]}({vec[j]:+.3f})" for j in neg_idx]
        print(f"svd_{i+1} = +[{', '.join(pos_terms)}]  |  -[{', '.join(neg_terms)}]")

if __name__ == "__main__":
    main(top_n=12, max_components=30)  # می‌تونی max_components رو برداری تا همه رو چاپ کنه
