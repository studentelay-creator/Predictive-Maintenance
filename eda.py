import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl

# Enable path simplification globally
mpl.rcParams['path.simplify'] = True

def plot_all_features_distribution(df):
    numeric_cols = df.select_dtypes(include="number").columns.drop("failure_in_60sec", errors="ignore")
    df_melted = df[numeric_cols].melt(var_name="Feature", value_name="Value")

    g = sns.FacetGrid(df_melted, col="Feature", col_wrap=4, sharex=False, sharey=False, height=3)
    g.map(sns.histplot, "Value", kde=True, bins=30, color="steelblue")
    g.fig.suptitle("Distribution of All Numeric Features", fontsize=14)
    plt.tight_layout()
    plt.subplots_adjust(top=0.9)
    plt.savefig("plots/eda_feature_distributions.png")
    plt.show()

def plot_failure_label_boxplots_grid(df):
    if "failure_in_60sec" not in df.columns:
        return

    numeric_cols = df.select_dtypes(include="number").columns.drop("failure_in_60sec", errors="ignore")
    num_features = len(numeric_cols)
    cols = 3
    rows = (num_features + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = axes.flatten()

    for i, feature in enumerate(numeric_cols):
        sns.boxplot(x="failure_in_60sec", y=feature, data=df, ax=axes[i])
        axes[i].set_title(f"{feature} vs Failure Label")
        axes[i].set_xlabel("Failure Label")
        axes[i].set_ylabel(feature)

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Boxplots of Features by Failure Label", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("plots/eda_boxplots.png")
    plt.show()

def plot_failure_label_distribution(df):
    if "failure_in_60sec" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(x="failure_in_60sec", data=df, palette="Set2")
        plt.title("Failure Label Distribution")
        plt.xlabel("Failure Label")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig("plots/eda_failure_label_distribution.png")
        plt.show()

def run_eda(df):
    print("🔍 Data Overview:")
    print(df.info())
    print("\n📊 Descriptive Stats:")
    print(df.describe())

    print("\n❓ Missing Values:")
    print(df.isnull().sum())

    if "failure_in_60sec" in df.columns:
        print("\n⚖️ Failure Label Counts:")
        print(df["failure_in_60sec"].value_counts())
        plot_failure_label_distribution(df)

    plot_all_features_distribution(df)
    plot_failure_label_boxplots_grid(df)

    numeric_cols = df.select_dtypes(include="number").columns.drop("failure_in_60sec", errors="ignore")
    if len(numeric_cols) > 1:
        plt.figure(figsize=(10, 6))
        corr = df[numeric_cols.tolist() + ["failure_in_60sec"]].corr()
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Matrix")
        plt.tight_layout()
        plt.savefig("plots/eda_correlation_matrix.png")
        plt.show()