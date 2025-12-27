# AI-Powered Dog Activity Analyzer

## Project Overview
*   **Built and iterated on an AI prototype** to analyze dog activity and behavior patterns, experimenting with time-series and anomaly detection models to identify unusual changes in movement, rest, or feeding behavior.
*   **Built a Streamlit interface** to visualize dog activity trends, detected behavioral anomalies, and model outputs, enabling faster iteration and reducing analysis latency by 2–3 hours.

## Key Features
*   **Multi-Sensor Analysis**: Processes high-frequency accelerometer and gyroscope data from Neck and Back sensors.
*   **AI & Machine Learning**:
    *   **Anomaly Detection**: Comparison of Isolation Forest and One-Class SVM to detect outliers.
    *   **Unsupervised Clustering**: K-Means and DBSCAN algorithms to group movement patterns.
    *   **Supervised Classification**: Random Forest model to predict specific behaviors.
*   **Advanced Analytics**:
    *   **Neck vs Back Coordination**: Rolling correlation analysis to detect gait stability.
    *   **Health Insights**: Automated rule-based alerts for hyperactivity, inactivity, or asymmetry.
*   **Performance Optimization**: Intelligent Parquet caching system ensures instant data loading after the first run.
*   **Interactive Dashboard**:
    *   Dynamic time-series visualization.
    *   PCA 2D projection maps.
    *   Simulation sliders for window size and sensitivity.

## Installation & Setup

1.  **Install Dependencies**:
    ```bash
    pip install pandas plotly streamlit scikit-learn pyarrow
    ```

2.  **Run the Application**:
    ```bash
    streamlit run app.py
    ```

3.  **Usage**:
    *   Select a Dog ID from the sidebar.
    *   Click "Load & Analyze Data".
    *   Explore the tabs for different insights (Overview, Neck vs Back, Anomalies, Clustering).
    *   Use the sidebar to adjust AI parameters (Window Size, Sensitivity, Clusters).

## Dashboard Gallery

### 1. Health & Activity Overview
*Provides a high-level summary of the dog's activity levels and automatically flags potential health issues like hyperactivity or limping.*
![Health Overview](assets/overview.png)

### 2. Neck vs Back Analysis
*Visualizes leg-to-head coordination. High correlation suggests steady rhythmic movement (trotting), while low correlation implies independent head movement.*
![Neck vs Back](assets/neck_back.png)

### 3. Anomaly Detection
*Uses Isolation Forest to identify outliers in behavior. Red markers indicate sudden, unusual bursts of movement or irregularities.*
![Anomaly Detection](assets/anomaly.png)

### 4. Unsupervised Clustering (PCA)
*Groups similar behaviors together using K-Means clustering. The 2D PCA map reveals distinct behavioral states (e.g., walking vs. resting).*
![Clustering](assets/clustering.png)
