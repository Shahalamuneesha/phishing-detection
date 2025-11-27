# evaluate.py
import joblib
import pandas as pd
from feature_extraction import extract_features_from_url
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def urls_to_feature_df(df, url_col='url'):
    rows = []
    for u in df[url_col].astype(str).tolist():
        rows.append(extract_features_from_url(u))
    feat_df = pd.DataFrame(rows)
    return feat_df

def evaluate(model_path, csv_path):
    model = joblib.load(model_path)
    df = pd.read_csv(csv_path)
    X = urls_to_feature_df(df).drop(columns=['url'])
    y = df['label'].astype(int)

    y_pred = model.predict(X)
    print(classification_report(y, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y, y_pred))

    try:
        y_prob = model.predict_proba(X)[:,1]
        print("ROC-AUC:", roc_auc_score(y, y_prob))
    except:
        pass

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--csv', required=True)
    args = parser.parse_args()
    evaluate(args.model, args.csv)