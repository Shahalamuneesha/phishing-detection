# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
from feature_extraction import extract_features_from_url

def urls_to_feature_df(df, url_col='url'):
    rows = []
    for u in df[url_col].astype(str).tolist():
        rows.append(extract_features_from_url(u))
    feat_df = pd.DataFrame(rows)
    return feat_df

def prepare_data(csv_path):
    df = pd.read_csv(csv_path)
    feats = urls_to_feature_df(df, url_col='url')
    X = feats.drop(columns=['url'])
    y = df['label'].astype(int)
    return X, y

def train(csv_path, model_out='logreg_model.joblib'):
    X, y = prepare_data(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear'))
    ])

    param_grid = {'clf__C': [0.01, 0.1, 1, 10]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring='f1', n_jobs=-1)
    grid.fit(X_train, y_train)

    print("Best params:", grid.best_params_)

    best = grid.best_estimator_
    y_pred = best.predict(X_test)
    print("Classification report on test set:")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    try:
        y_proba = best.predict_proba(X_test)[:,1]
        print("ROC-AUC:", roc_auc_score(y_test, y_proba))
    except:
        pass

    joblib.dump(best, model_out)
    print(f"Saved model to {model_out}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--out', default='logreg_model.joblib')
    args = parser.parse_args()
    train(args.csv, args.out)