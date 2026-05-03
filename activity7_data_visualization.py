# Activity 7 - Data Visualization
# Name: Sophia Phoebe I. Erilla
# ID: TUPM-25-0095

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import webbrowser
from matplotlib.animation import FuncAnimation, PillowWriter

student_name = "Sophia Phoebe I. Erilla"
student_id = "TUPM-25-0095"

# Extract last 3 digits from ID
digits = ''.join([char for char in student_id if char.isdigit()])
id_num = int(digits[-3:])

color1 = f"#{(id_num * 7) % 256:02x}{(id_num * 3) % 256:02x}{(id_num * 5) % 256:02x}"
color2 = f"#{(id_num * 2) % 256:02x}{(id_num * 9) % 256:02x}{(id_num * 4) % 256:02x}"

# STEP 1: Load dataset
dataset_path = "spotify_top_1000_tracks.csv"
df = pd.read_csv(dataset_path, encoding="utf-8")

print("Dataset loaded successfully!")
print(df.head(3))

# STEP 2: Preprocess date and year
df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
df["year"] = df["release_date"].dt.year
df["release_year"] = df["year"]

print("\nPreprocessing complete!")
print(df[["track_name", "artist", "release_year"]].head())

# STEP 3: Clean text columns
df["track_name"] = df["track_name"].str.strip()
df["artist"] = df["artist"].str.strip()
df["album"] = df["album"].str.strip()

df["year"] = df["year"].fillna(0).astype(int)
df["release_year"] = df["release_year"].fillna(0).astype(int)

cols_to_drop = ["spotify_url", "id", "release_date", "time_signature", "key", "mode"]
df = df.drop(columns=cols_to_drop, errors="ignore")

df = df.drop_duplicates(subset=["track_name", "artist"], keep="first")

print("\nData cleaning complete!")
print("Final row count:", len(df))

# STEP 4: Tempo category
tempo_bins = [0, 100, 140, np.inf]
tempo_labels = ["Slow", "Medium", "Fast"]

if "tempo" in df.columns:
    df["tempo_category"] = pd.cut(df["tempo"], bins=tempo_bins, labels=tempo_labels, right=False)
    print("Tempo category created.")
else:
    print("Tempo column not found.")

# 1. Histogram - Popularity Distribution
plt.figure(figsize=(10, 6))
plt.hist(df["popularity"], bins=40, color="indianred", edgecolor="darkred")
plt.title("Distribution of Song Popularity", fontsize=14)
plt.xlabel("Popularity Score (0-100)")
plt.ylabel("Frequency")
plt.grid(True, linestyle="--", alpha=0.7)
plt.show()

# 2. Boxplot - Popularity by Release Year
plt.figure(figsize=(12, 6))
sns.boxplot(x="year", y="popularity", data=df, palette="viridis")
plt.title("Popularity Distribution by Release Year", fontsize=14)
plt.xlabel("Release Year")
plt.ylabel("Popularity Score")
plt.xticks(rotation=45)
plt.grid(True, linestyle="--", alpha=0.7)
plt.show()

# 3. Scatter Plot - Duration vs Popularity
plt.figure(figsize=(10, 6))
sns.scatterplot(x="duration_min", y="popularity", data=df, alpha=0.6, color="darkorange")
plt.title("Song Duration vs. Popularity", fontsize=14)
plt.xlabel("Duration (minutes)")
plt.ylabel("Popularity Score (0-100)")
plt.grid(True, linestyle="--", alpha=0.7)
plt.show()

# 4. Pair Plot
key_features = ["duration_min", "popularity"]

sns.pairplot(
    df[key_features],
    diag_kind="kde",
    corner=True,
    plot_kws={"alpha": 0.6, "color": "#990000"}
)
plt.suptitle("Pair Plot of Duration and Popularity", y=1.02, fontsize=16)
plt.show()

# 5. Joint Plot
sns.jointplot(
    x="duration_min",
    y="popularity",
    data=df,
    kind="scatter",
    height=8,
    marginal_kws={"bins": 30, "color": "gray", "edgecolor": "black"},
    joint_kws={"alpha": 0.6, "color": "darkred"}
)
plt.suptitle("Joint Distribution of Duration and Popularity", y=1.02, fontsize=14)
plt.show()

# 6. Animated Line Chart
yearly_popularity = df.groupby("year")["popularity"].mean().reset_index()
yearly_popularity = yearly_popularity[yearly_popularity["year"] > 0]
yearly_popularity = yearly_popularity.sort_values("year")

fig, ax = plt.subplots(figsize=(10, 6))
ax.set_xlim(yearly_popularity["year"].min(), yearly_popularity["year"].max())
ax.set_ylim(0, yearly_popularity["popularity"].max() * 1.1)

line, = ax.plot([], [], color="royalblue", linewidth=2.5, label="Average Popularity")

ax.set_title("Evolution of Track Popularity Over Time", fontsize=14, color="navy")
ax.set_xlabel("Year of Release")
ax.set_ylabel("Average Popularity")
ax.legend(loc="upper left")
plt.tight_layout()

def animate(i):
    x = yearly_popularity["year"][:i]
    y = yearly_popularity["popularity"][:i]
    line.set_data(x, y)
    return line,

ani = FuncAnimation(fig, animate, frames=len(yearly_popularity), interval=100, repeat=False)

gif_path = os.path.abspath("yearly_popularity_trend.gif")
ani.save(gif_path, writer=PillowWriter(fps=10))

print("\nGIF saved successfully at:", gif_path)
webbrowser.open(f"file://{gif_path}")
plt.close(fig)