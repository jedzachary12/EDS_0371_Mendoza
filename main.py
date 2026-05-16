# ============================================================
# ENV-03: Diurnal Ozone Cycles
# Automated Environmental Engineering Analytics Pipeline
# Agglomerative Clustering Version
# ============================================================

# =========================
# IMPORT LIBRARIES
# =========================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import skew, kurtosis, zscore
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from matplotlib.animation import FuncAnimation

warnings.filterwarnings("ignore")

# ============================================================
# CLASS: AIR QUALITY PIPELINE
# ============================================================

class AirQualityPipeline:

    # ========================================================
    # INITIALIZATION
    # ========================================================

    def __init__(self, dataset_path):

        self.dataset_path = dataset_path
        self.df = None
        self.cleaned_df = None

        # Create output folders automatically
        os.makedirs("outputs", exist_ok=True)
        os.makedirs("data", exist_ok=True)

    # ========================================================
    # DATA INGESTION
    # ========================================================

    def load_dataset(self):

        try:

            print("\n[INFO] Loading dataset...")

            self.df = pd.read_csv(self.dataset_path)

            print("[SUCCESS] Dataset Loaded Successfully.")
            print(f"[INFO] Dataset Shape: {self.df.shape}")

            return self.df

        except FileNotFoundError:

            print("[ERROR] Dataset file not found.")

        except Exception as e:

            print(f"[ERROR] Unexpected Error: {e}")

    # ========================================================
    # DATA CLEANING PIPELINE
    # ========================================================

    def clean_dataset(self):

        try:

            print("\n[INFO] Cleaning Dataset...")

            df = self.df.copy()

            # Remove duplicates
            duplicate_count = df.duplicated().sum()

            df = df.drop_duplicates()

            print(f"[INFO] Removed Duplicates: {duplicate_count}")

            # Convert date column
            df['date'] = pd.to_datetime(df['date'])

            # Convert numerical columns
            numerical_columns = [
                'temperature_c',
                'humidity_percent',
                'wind_speed_kmph',
                'pm2_5',
                'pm10',
                'aqi'
            ]

            for column in numerical_columns:

                df[column] = pd.to_numeric(
                    df[column],
                    errors='coerce'
                )

            # Remove null values
            null_count = df.isnull().sum().sum()

            df = df.dropna()

            print(f"[INFO] Removed Null Values: {null_count}")

            # ====================================================
            # UNIQUE FILTER LOGIC
            # ====================================================

            # Humidity > 55%
            # Wind Speed > 10 km/h

            df = df[
                (df['humidity_percent'] > 55) &
                (df['wind_speed_kmph'] > 10)
            ]

            print(f"[INFO] Shape After Filtering: {df.shape}")

            self.cleaned_df = df

            # Save cleaned dataset
            df.to_csv(
                "data/dataset_cleaned.csv",
                index=False
            )

            print("[SUCCESS] Cleaned Dataset Saved.")

        except Exception as e:

            print(f"[ERROR] Cleaning Error: {e}")

    # ========================================================
    # FEATURE ENGINEERING
    # ========================================================

    def feature_engineering(self):

        try:

            print("\n[INFO] Performing Feature Engineering...")

            df = self.cleaned_df.copy()

            # Hour Feature
            df['hour'] = df['date'].dt.hour

            # Ozone Proxy Formula
            df['ozone_proxy'] = (
                0.45 * df['aqi'] +
                0.35 * df['pm2_5'] -
                0.20 * df['humidity_percent']
            ) / 10

            # PM Ratio
            df['pm_ratio'] = (
                df['pm2_5'] /
                (df['pm10'] + 1)
            )

            # Air Density Index
            df['air_density_index'] = (
                df['humidity_percent'] *
                df['pm10']
            ) / (df['wind_speed_kmph'] + 1)

            self.cleaned_df = df

            print("[SUCCESS] Feature Engineering Complete.")

        except Exception as e:

            print(f"[ERROR] Feature Engineering Error: {e}")

    # ========================================================
    # OUTLIER DETECTION
    # ========================================================

    def remove_outliers(self):

        try:

            print("\n[INFO] Removing Outliers...")

            df = self.cleaned_df.copy()

            z_scores = np.abs(
                zscore(df['ozone_proxy'])
            )

            df = df[z_scores < 3]

            self.cleaned_df = df

            print(f"[INFO] Shape After Outlier Removal: {df.shape}")

        except Exception as e:

            print(f"[ERROR] Outlier Removal Error: {e}")

    # ========================================================
    # DESCRIPTIVE STATISTICS
    # ========================================================

    def compute_statistics(self):

        try:

            print("\n[INFO] Computing Statistics...")

            df = self.cleaned_df

            ozone = df['ozone_proxy']

            mean_value = np.mean(ozone)
            median_value = np.median(ozone)
            std_value = np.std(ozone)
            variance_value = np.var(ozone)
            skewness_value = skew(ozone)
            kurtosis_value = kurtosis(ozone)

            print("\n========== DESCRIPTIVE STATISTICS ==========")

            print(f"Mean: {mean_value:.4f}")
            print(f"Median: {median_value:.4f}")
            print(f"Standard Deviation: {std_value:.4f}")
            print(f"Variance: {variance_value:.4f}")
            print(f"Skewness: {skewness_value:.4f}")
            print(f"Kurtosis: {kurtosis_value:.4f}")

            stats_df = pd.DataFrame({

                "Metric": [
                    "Mean",
                    "Median",
                    "Standard Deviation",
                    "Variance",
                    "Skewness",
                    "Kurtosis"
                ],

                "Value": [
                    mean_value,
                    median_value,
                    std_value,
                    variance_value,
                    skewness_value,
                    kurtosis_value
                ]

            })

            stats_df.to_csv(
                "outputs/descriptive_statistics.csv",
                index=False
            )

            print("[SUCCESS] Statistics Saved.")

        except Exception as e:

            print(f"[ERROR] Statistics Error: {e}")

    # ========================================================
    # CORRELATION ANALYSIS
    # ========================================================

    def correlation_analysis(self):

        try:

            print("\n[INFO] Performing Correlation Analysis...")

            df = self.cleaned_df

            correlation_matrix = df[[
                'ozone_proxy',
                'temperature_c',
                'humidity_percent',
                'pm2_5',
                'pm10',
                'aqi'
            ]].corr()

            print(correlation_matrix)

            correlation_matrix.to_csv(
                "outputs/correlation_matrix.csv"
            )

            # ====================================================
            # HEATMAP
            # ====================================================

            plt.figure(figsize=(8, 6))

            plt.imshow(
                correlation_matrix,
                cmap='coolwarm'
            )

            plt.colorbar()

            plt.xticks(
                range(len(correlation_matrix.columns)),
                correlation_matrix.columns,
                rotation=45
            )

            plt.yticks(
                range(len(correlation_matrix.columns)),
                correlation_matrix.columns
            )

            plt.title("Correlation Heatmap")

            plt.tight_layout()

            plt.savefig(
                "outputs/correlation_heatmap.png"
            )

            plt.close()

            print("[SUCCESS] Correlation Heatmap Saved.")

        except Exception as e:

            print(f"[ERROR] Correlation Error: {e}")

    # ========================================================
    # CLUSTERING
    # ========================================================

    def clustering_analysis(self):

        try:

            print("\n[INFO] Running Agglomerative Clustering...")

            df = self.cleaned_df.copy()

            features = df[[
                'ozone_proxy',
                'temperature_c',
                'humidity_percent',
                'pm2_5',
                'pm10'
            ]]

            scaler = StandardScaler()

            scaled_features = scaler.fit_transform(features)

            model = AgglomerativeClustering(
                n_clusters=3
            )

            clusters = model.fit_predict(
                scaled_features
            )

            df['cluster'] = clusters

            self.cleaned_df = df

            cluster_table = df.groupby('cluster')[[
                'ozone_proxy',
                'pm2_5',
                'pm10'
            ]].mean()

            print("\n========== CLUSTER TABLE ==========")
            print(cluster_table)

            cluster_table.to_csv(
                "outputs/cluster_statistics.csv"
            )

            print("[SUCCESS] Clustering Complete.")

        except Exception as e:

            print(f"[ERROR] Clustering Error: {e}")

    # ========================================================
    # VISUALIZATION MODULE
    # ========================================================

    def generate_visualizations(self):

        try:

            print("\n[INFO] Generating Visualizations...")

            df = self.cleaned_df

            # ====================================================
            # SCATTER PLOT
            # ====================================================

            plt.figure(figsize=(8, 6))

            plt.scatter(
                df['temperature_c'],
                df['ozone_proxy'],
                c=df['cluster']
            )

            plt.xlabel("Temperature (C)")
            plt.ylabel("Ozone Proxy")

            plt.title(
                "Agglomerative Clustered Ozone Cycles"
            )

            plt.savefig(
                "outputs/cluster_scatter.png"
            )

            plt.close()

            # ====================================================
            # HISTOGRAM
            # ====================================================

            plt.figure(figsize=(8, 6))

            plt.hist(
                df['ozone_proxy'],
                bins=20
            )

            plt.title("Ozone Proxy Distribution")

            plt.xlabel("Ozone Proxy")
            plt.ylabel("Frequency")

            plt.savefig(
                "outputs/ozone_histogram.png"
            )

            plt.close()

            # ====================================================
            # BOXPLOT
            # ====================================================

            plt.figure(figsize=(8, 6))

            plt.boxplot(df['ozone_proxy'])

            plt.title(
                "Boxplot of Ozone Proxy"
            )

            plt.savefig(
                "outputs/ozone_boxplot.png"
            )

            plt.close()

            print("[SUCCESS] Static Visualizations Saved.")

        except Exception as e:

            print(f"[ERROR] Visualization Error: {e}")

    # ========================================================
    # ANIMATION MODULE
    # ========================================================

    def generate_animations(self):

        try:

            print("\n[INFO] Generating Animations...")

            df = self.cleaned_df

            # ====================================================
            # ANIMATION 1
            # ====================================================

            fig, ax = plt.subplots(
                figsize=(7, 5)
            )

            def animate(i):

                ax.clear()

                subset = df.iloc[:i+10]

                ax.scatter(
                    subset['hour'],
                    subset['ozone_proxy'],
                    c=subset['cluster']
                )

                ax.set_title(
                    "Animated Ozone Trend"
                )

                ax.set_xlabel("Hour")
                ax.set_ylabel("Ozone Proxy")

            animation = FuncAnimation(
                fig,
                animate,
                frames=min(50, len(df)),
                interval=200
            )

            animation.save(
                "outputs/animated_ozone.gif",
                writer='pillow'
            )

            plt.close()

            # ====================================================
            # ANIMATION 2
            # ====================================================

            fig, ax = plt.subplots(
                figsize=(7, 5)
            )

            def animate_hist(i):

                ax.clear()

                subset = df.iloc[:i+10]

                ax.hist(
                    subset['pm2_5'],
                    bins=15
                )

                ax.set_title(
                    "Animated PM2.5 Distribution"
                )

            animation2 = FuncAnimation(
                fig,
                animate_hist,
                frames=min(50, len(df)),
                interval=200
            )

            animation2.save(
                "outputs/animated_pm25.gif",
                writer='pillow'
            )

            plt.close()

            print("[SUCCESS] Animations Saved.")

        except Exception as e:

            print(f"[ERROR] Animation Error: {e}")

    # ========================================================
    # SAVE FINAL DATASET
    # ========================================================

    def save_final_dataset(self):

        try:

            self.cleaned_df.to_csv(
                "data/final_clustered_dataset.csv",
                index=False
            )

            print("[SUCCESS] Final Dataset Saved.")

        except Exception as e:

            print(f"[ERROR] Save Error: {e}")

# ============================================================
# MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    print("\n================================================")
    print("ENV-03: DIURNAL OZONE CYCLES ANALYTICS PIPELINE")
    print("================================================")

    pipeline = AirQualityPipeline(
        "data/dataset_original.csv"
    )

    pipeline.load_dataset()

    pipeline.clean_dataset()

    pipeline.feature_engineering()

    pipeline.remove_outliers()

    pipeline.compute_statistics()

    pipeline.correlation_analysis()

    pipeline.clustering_analysis()

    pipeline.generate_visualizations()

    pipeline.generate_animations()

    pipeline.save_final_dataset()

    print("\n================================================")
    print("PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
    print("================================================")