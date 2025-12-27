from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import numpy as np

def train_anomaly_detector(features_df, contamination=0.05, model_type='isolation_forest'):
    """
    Trains an anomaly detection model.
    model_type: 'isolation_forest' or 'one_class_svm'
    """
    if model_type == 'one_class_svm':
        # Nu typically close to contamination upper bound
        model = OneClassSVM(nu=contamination, kernel='rbf', gamma='scale')
    else:
        model = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    
    preds = model.fit_predict(features_df)
    
    # OCSVM and IsoForest both return -1 for outliers
    
    scores = np.zeros(len(features_df))
    try:
        scores = model.decision_function(features_df)
    except:
        pass # Some models might not have decision_function easily accessible
    
    results_df = features_df.copy()
    results_df['anomaly_label'] = preds
    results_df['anomaly_score'] = scores
    
    return model, results_df

def train_activity_classifier(features_df, labels):
    """
    Trains a Random Forest classifier to predict activity labels.
    Handles <undefined> labels by filtering them out during training.
    """
    # Combine for filtering
    data = features_df.copy()
    data['target'] = labels
    
    # Filter valid labels
    valid_data = data[data['target'] != '<undefined>']
    
    if valid_data.empty:
        return None, 0.0, None
        
    X = valid_data.drop(columns=['target'])
    y = valid_data['target']
    
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)
    
    preds = clf.predict(features_df) 
    
    valid_preds = clf.predict(X)
    acc = accuracy_score(y, valid_preds)
    
    return clf, acc, preds

def train_clustering(features_df, n_clusters=3, algorithm='kmeans'):
    """
    Applies clustering.
    algorithm: 'kmeans' or 'dbscan'
    """
    if algorithm == 'dbscan':
        # eps and min_samples need tuning based on data scale
        # Doing a rough heuristic or fixed value for demo
        model = DBSCAN(eps=0.5, min_samples=5)
        clusters = model.fit_predict(features_df)
    else:
        model = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = model.fit_predict(features_df)
        
    return clusters

def compute_pca(features_df, n_components=2):
    """
    Projects features into 2D space for visualization.
    """
    pca = PCA(n_components=n_components)
    components = pca.fit_transform(features_df)
    pca_df = pd.DataFrame(data=components, columns=['PC1', 'PC2'], index=features_df.index)
    return pca_df

def generate_health_insights(df, label_col='Predicted_Behavior'):
    """
    Generates rule-based health insights.
    """
    insights = []
    
    # 1. Inactivity Check
    # Assuming 'Rest' or low magnitude indicates inactivity.
    # If using predicted labels:
    if label_col in df.columns:
        counts = df[label_col].value_counts(normalize=True)
        rest_percent = counts.get('Rest', 0) * 100
        if rest_percent > 80:
            insights.append({"type": "warning", "msg": f"High Inactivity Detected: Dog spent {rest_percent:.1f}% of time resting."})
        elif rest_percent < 20:
            insights.append({"type": "info", "msg": f"High Activity Level: Dog spent only {rest_percent:.1f}% of time resting."})
            
    # 2. Sensor Disagreement (Limping/Asymmetry potential)
    if 'NeckBack_Corr' in df.columns:
        # Check low correlation moments during movement
        active_mask = df['ABack_Mag'] > 0.1 # Very rough threshold for active
        low_corr = df[active_mask & (df['NeckBack_Corr'] < 0.2)]
        if len(low_corr) > 100: # Arbitrary counts
            insights.append({"type": "warning", "msg": "Frequent Neck-Back Sensor Disagreement detected during movement. Check for loose harness or potential gait asymmetry."})

    return insights
