import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import data_loader
import features
import modeling

st.set_page_config(page_title="Dog Activity Analyzer", layout="wide")

st.title("🐾 AI-Powered Dog Activity Analyzer")

# --- Sidebar: Data Selection ---
st.sidebar.header("Data Selection")

# 1. Load Metadata
metadata_df = data_loader.load_metadata()
if metadata_df.empty:
    st.error("Could not load DogInfo.csv. Please ensure the file exists.")
    st.stop()

# Filter by Breed (Optional)
all_breeds = ["All"] + sorted(metadata_df['Breed'].unique().tolist())
selected_breed = st.sidebar.selectbox("Filter by Breed", all_breeds)

if selected_breed != "All":
    filtered_dogs = metadata_df[metadata_df['Breed'] == selected_breed]
else:
    filtered_dogs = metadata_df

dog_ids = filtered_dogs['DogID'].unique()
selected_dog_id = st.sidebar.selectbox("Select Dog ID", dog_ids)

# Display Dog Info
dog_info = metadata_df[metadata_df['DogID'] == selected_dog_id].iloc[0]
st.sidebar.subheader("Dog Profile")
st.sidebar.write(f"**Breed:** {dog_info['Breed']}")
st.sidebar.write(f"**Age:** {dog_info['Age months']} months")
st.sidebar.write(f"**Weight:** {dog_info['Weight']} kg")
st.sidebar.write(f"**Gender:** {'Male' if dog_info['Gender']==1 else 'Female'}")

# --- Sidebar: Configuration ---
st.sidebar.markdown("---")
st.sidebar.header("Analysis Settings")
window_size = st.sidebar.slider("Simulate Window Size (samples)", 10, 200, 50, help="Smaller windows capture faster movements.")
contamination = st.sidebar.slider("Anomaly Sensitivity", 0.01, 0.2, 0.05)
anomaly_model_type = st.sidebar.selectbox("Anomaly Model", ["isolation_forest", "one_class_svm"])
cluster_algo = st.sidebar.selectbox("Clustering Algorithm", ["kmeans", "dbscan"])
if cluster_algo == 'kmeans':
    n_clusters = st.sidebar.slider("K Clusters", 2, 10, 3)
else:
    n_clusters = None # Unused for DBSCAN

# --- Main Loading State ---
if st.sidebar.button("Load & Analyze Data"):
    with st.spinner(f"Loading data for Dog {selected_dog_id}... (Cache enabled)"):
        df = data_loader.load_dog_data(selected_dog_id)
    
    if df.empty:
        st.warning(f"No movement data found for Dog {selected_dog_id} in DogMoveData.csv.")
    else:
        st.success(f"Loaded {len(df)} rows for Dog {selected_dog_id}.")
        
        # --- Preprocessing & Feature Engineering ---
        with st.spinner("Extracting Features..."):
            df = features.calculate_vector_magnitudes(df)
            
            # Sliding window features with DYNAMIC window size
            feat_df = features.extract_sliding_features(df, window_size=window_size)
            
            # Align indices
            analyzed_df = df.loc[feat_df.index].copy()
            analyzed_df = pd.concat([analyzed_df, feat_df], axis=1)
            
            # Adv Features
            analyzed_df = features.calculate_neck_back_features(analyzed_df, window_size=window_size)

        # --- Anomaly Detection ---
        with st.spinner(f"Detecting Anomalies using {anomaly_model_type}..."):
            model, results_df = modeling.train_anomaly_detector(feat_df, contamination=contamination, model_type=anomaly_model_type)
            analyzed_df['anomaly_label'] = results_df['anomaly_label']
            analyzed_df['anomaly_score'] = results_df['anomaly_score']

        # --- Activity Classifier ---
        # We run this always if labels exist, to power the "Predicted Behavior" insights
        if 'Behavior_1' in analyzed_df.columns:
             with st.spinner("Training Classifier..."):
                clf, acc, preds = modeling.train_activity_classifier(feat_df, analyzed_df['Behavior_1'])
                if clf:
                    analyzed_df['Predicted_Behavior'] = preds

        
        # --- Dashboard Visualizations ---
        
        tab_overview, tab_neckback, tab_anomaly, tab_cluster = st.tabs([
            "Overview & Health", "Neck vs Back Analysis", "Anomaly Detection", "Clustering & PCA"
        ])

        # === TAB 1: Overview & Health ===
        with tab_overview:
            st.subheader(f"Health & Activity Insights")
            
            # Generate Health Insights
            insights = modeling.generate_health_insights(analyzed_df)
            if insights:
                for insight in insights:
                    if insight['type'] == 'warning':
                        st.warning(insight['msg'])
                    else:
                        st.info(insight['msg'])
            else:
                st.success("No abnormal health patterns detected based on current heuristics.")

            st.markdown("---")
            
            # General Activity Plot
            st.subheader("Raw Activity Overview")
            st.line_chart(analyzed_df[['ABack_Mag', 'ANeck_Mag']].iloc[::10])
            st.caption("ℹ️ **How to read this:** The blue lines show how much the dog is moving over time. Taller spikes indicate vigorous activity (like running or shaking), while flat lines indicate the dog is resting or staying still.")

        # === TAB 2: Neck vs Back ===
        with tab_neckback:
            st.subheader("Neck vs Back Sensor Coordination")
            
            col_nb1, col_nb2 = st.columns(2)
            
            # Time series of correlation
            fig_corr = px.line(analyzed_df.iloc[::10], x='t_sec', y='NeckBack_Corr', title="Moving Correlation (Neck vs Back)")
            col_nb1.plotly_chart(fig_corr, use_container_width=True)
            col_nb1.info("ℹ️ **What is Correlation?** \n\n* **High (near 1.0):** The head and body move together (e.g., trotting forward).\n* **Low (near 0.0):** Independent movement (e.g., stopping to look around).")
            
            # Scatter comparison
            fig_scatter = px.scatter(analyzed_df.iloc[::20], x='ABack_Mag', y='ANeck_Mag', title="Back vs Neck Intensity Scatter", opacity=0.3)
            col_nb2.plotly_chart(fig_scatter, use_container_width=True)
            col_nb2.info("ℹ️ **What is this Scatter?**\n\n* **Diagonal Line:** Balanced movement (Neck and Back intensity are equal).\n* **Spread Out:** Uneven movement, which might happen during complex play or if the sensor is loose.")

        # === TAB 3: Anomaly Detection ===
        with tab_anomaly:
            st.subheader(f"Anomaly Detection ({anomaly_model_type})")
            
            chart_df = analyzed_df
            if len(chart_df) > 20000:
                st.info("Downsampling data for chart performance (showing every 10th point).")
                chart_df = analyzed_df.iloc[::10, :]

            fig = go.Figure()
            # Plot Accelerometer Magnitude
            fig.add_trace(go.Scatter(x=chart_df['t_sec'], y=chart_df['ABack_Mag'], mode='lines', name='Back Accel Mag', line=dict(color='blue', width=1), opacity=0.7))
            # Highlight Anomalies
            anomalies = chart_df[chart_df['anomaly_label'] == -1]
            fig.add_trace(go.Scatter(x=anomalies['t_sec'], y=anomalies['ABack_Mag'], mode='markers', name='Anomaly', marker=dict(color='red', size=4, symbol='x')))

            fig.update_layout(title="Anomalies in Movement", xaxis_title="Time (s)", yaxis_title="Mag (g)", template="plotly_white", height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("""
            > **🧪 What does this mean?** 
            > * The **Blue Line** is the dog's movement intensity.
            > * The **Red X marks** are "Anomalies" — moments where the AI detected something unusual.
            > * This could be a sudden stumble, a burst of energy, or a movement that doesn't fit the dog's normal pattern.
            """)

            # Anomaly Stats
            col1, col2 = st.columns(2)
            total_points = len(analyzed_df)
            anomaly_points = len(analyzed_df[analyzed_df['anomaly_label'] == -1])
            percent_anomaly = (anomaly_points / total_points) * 100
            col1.metric("Total Data Points", total_points)
            col2.metric(f"Anomalies ({anomaly_model_type})", f"{anomaly_points} ({percent_anomaly:.2f}%)")

        # === TAB 4: Clustering & PCA ===
        with tab_cluster:
            st.subheader(f"Unsupervised Analysis: {cluster_algo.upper()}")
            
            with st.spinner(f"Running {cluster_algo}..."):
                clusters = modeling.train_clustering(feat_df, n_clusters=n_clusters, algorithm=cluster_algo)
                pca_df = modeling.compute_pca(feat_df, n_components=2)
                
                # Join for plotting
                pca_plot_df = pca_df.copy()
                if 'Behavior_1' in analyzed_df.columns:
                    pca_plot_df['Behavior_1'] = analyzed_df['Behavior_1']
                
                pca_plot_df['Cluster'] = clusters.astype(str)

            # PCA Plot
            title_str = f"PCA (Colored by {cluster_algo.upper()} Clusters)"
            if cluster_algo == 'dbscan':
                title_str += " [-1 is Noise]"
                
            fig_pca_cluster = px.scatter(
                pca_plot_df,
                x='PC1', y='PC2',
                color='Cluster',
                title=title_str,
                template="plotly_white"
            )
            st.plotly_chart(fig_pca_cluster, use_container_width=True)
            
            st.markdown("""
            > **🗺️ How to read this map:**
            > * This is a "map" of your dog's behaviors.
            > * Each **Dot** is a specific moment in time.
            > * Dots that are **close together** mean the dog was doing similar things (e.g., all "Walking" dots group together).
            > * The **Color** shows how the AI has recognized different groups of behaviors automatically.
            """)

else:
    st.info("Select a dog from the sidebar and click 'Load & Analyze Data' to begin.")
