
import pandas as pd
import numpy as np
import shap
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, RocCurveDisplay
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
from .utils import set_all_seeds

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def build_xy(author_metrics, labels_df, features, dropna=True):
    df = author_metrics.merge(labels_df, on='author_id', how='inner')
    df = df[df['label'].isin(['CB','DO'])].copy()
    y = (df['label']=='CB').astype(int).values
    X = df[features].copy()
    if dropna:
        good = ~X.isna().any(axis=1)
        X = X.loc[good]
        y = y[good.values]
    return X, y, df.loc[X.index, 'author_id']

def get_models(cfg):
    models = {}
    mcfg = cfg['modeling']['models']

    models['rf'] = RandomForestClassifier(
        n_estimators=mcfg['rf']['n_estimators'],
        max_depth=mcfg['rf']['max_depth'],
        class_weight=mcfg['rf']['class_weight'],
        random_state=cfg['experiment']['random_seed']
    )
    models['xgb'] = xgb.XGBClassifier(
        n_estimators=mcfg['xgb']['n_estimators'],
        learning_rate=mcfg['xgb']['learning_rate'],
        max_depth=mcfg['xgb']['max_depth'],
        subsample=mcfg['xgb']['subsample'],
        colsample_bytree=mcfg['xgb']['colsample_bytree'],
        objective='binary:logistic',
        eval_metric='logloss',
        random_state=cfg['experiment']['random_seed']
    )
    models['lgbm'] = lgb.LGBMClassifier(
        n_estimators=mcfg['lgbm']['n_estimators'],
        learning_rate=mcfg['lgbm']['learning_rate'],
        num_leaves=mcfg['lgbm']['num_leaves'],
        subsample=mcfg['lgbm']['subsample'],
        colsample_bytree=mcfg['lgbm']['colsample_bytree'],
        random_state=cfg['experiment']['random_seed']
    )
    models['knn'] = KNeighborsClassifier(n_neighbors=mcfg['knn']['n_neighbors'])
    models['svm_rbf'] = Pipeline([
        ('sc', StandardScaler()),
        ('clf', SVC(C=mcfg['svm_rbf']['C'], gamma=mcfg['svm_rbf']['gamma'], probability=True,
                    random_state=cfg['experiment']['random_seed']))
    ])
    models['logreg'] = Pipeline([
        ('sc', StandardScaler()),
        ('clf', LogisticRegression(C=mcfg['logreg']['C'], penalty=mcfg['logreg']['penalty'],
                                   max_iter=2000, random_state=cfg['experiment']['random_seed']))
    ])
    models['gb'] = GradientBoostingClassifier(random_state=cfg['experiment']['random_seed'])
    return models

def evaluate_models(models, X, y, figdir):
    results = []
    for name, model in models.items():
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        model.fit(X_tr, y_tr)
        prob = model.predict_proba(X_te)[:,1] if hasattr(model, 'predict_proba') else model.decision_function(X_te)
        pred = (prob >= 0.5).astype(int)
        acc = accuracy_score(y_te, pred)
        prec = precision_score(y_te, pred)
        rec = recall_score(y_te, pred)
        f1 = f1_score(y_te, pred)
        try:
            auc = roc_auc_score(y_te, prob)
        except Exception:
            auc = np.nan
        results.append([name, acc, prec, rec, f1, auc])

        # ROC
        try:
            disp = RocCurveDisplay.from_predictions(y_te, prob)
            plt.gca().set_title(f"ROC — {name}")
            plt.tight_layout()
            plt.savefig(f"{figdir}/ROC_{name}.png", dpi=200)
            plt.clf()
        except Exception:
            pass
    cols = ['Model','Accuracy','Precision','Recall','F1','ROC_AUC']
    return pd.DataFrame(results, columns=cols)

def shap_summary(model, X, figpath):
    try:
        if 'xgb' in model.__class__.__name__.lower() or 'XGB' in str(model):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X)
            shap.summary_plot(shap_values, X, show=False)
            plt.tight_layout()
            plt.savefig(figpath, dpi=200)
            plt.clf()
        elif 'lgb' in model.__class__.__name__.lower():
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X)
            shap.summary_plot(shap_values, X, show=False)
            plt.tight_layout()
            plt.savefig(figpath, dpi=200)
            plt.clf()
    except Exception as e:
        print('SHAP failed:', e)
