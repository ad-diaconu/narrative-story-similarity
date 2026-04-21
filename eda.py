import json
import os
import unicodedata
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from tqdm import tqdm

try:
    import spacy
    import textstat
    from textblob import TextBlob
    nlp = spacy.load("en_core_web_sm")
    ADVANCED_NLP_AVAILABLE = True
except ImportError:
    print("[!] Missing NLP libraries. Run: pip install spacy textstat textblob && python -m spacy download en_core_web_sm")
    ADVANCED_NLP_AVAILABLE = False

CLASSIFICATION_DATA = "data/train/synthetic_data_for_classification.jsonl"
CONTRASTIVE_DATA = "data/train/synthetic_data_for_contrastive_learning.jsonl"

def clean_text(text: str) -> str:
    """Standardizes unicode characters and removes strange artifacts."""
    if not isinstance(text, str):
        return ""
   
    try:
        text = text.encode('latin1').decode('unicode_escape')
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass 
    return unicodedata.normalize('NFKC', text)



def calculate_jaccard(text1: str, text2: str) -> float:
    set1 = set(text1.lower().split())
    set2 = set(text2.lower().split())
    if not set1 and not set2:
        return 0.0
    return len(set1.intersection(set2)) / len(set1.union(set2))


def calculate_ner_overlap(text1: str, text2: str) -> float:
    """Calculates Jaccard overlap specifically for Names, Orgs, and Locations."""
    if not ADVANCED_NLP_AVAILABLE:
        return 0.0
    doc1 = nlp(text1)
    doc2 = nlp(text2)
    ents1 = set([ent.text.lower() for ent in doc1.ents if ent.label_ in ['PERSON', 'ORG', 'GPE']])
    ents2 = set([ent.text.lower() for ent in doc2.ents if ent.label_ in ['PERSON', 'ORG', 'GPE']])
    if not ents1 and not ents2:
        return 0.0
    return len(ents1.intersection(ents2)) / len(ents1.union(ents2))


def plot_top_ngrams(anchors: list[str], similars: list[str], dissimilars: list[str], dataset_type: str, top_k: int = 10):
    print(f"Computing N-Grams for {dataset_type}...")
    
    def get_ngrams(texts, n):
        ngrams = []
        for text in texts:
            words = text.lower().split()
            ngrams.extend([" ".join(words[i:i+n]) for i in range(len(words)-n+1)])
        return Counter(ngrams).most_common(top_k)

    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle(f"Top {top_k} Most Frequent N-Grams ({dataset_type.capitalize()})", fontsize=16, fontweight='bold')

    n_gram_sizes = [3, 4, 5]
    roles = [(anchors, "Anchor"), (similars, "Similar"), (dissimilars, "Dissimilar")]

    for i, n in enumerate(n_gram_sizes):
        for j, (texts, role) in enumerate(roles):
            top_n = get_ngrams(texts, n)
            if not top_n:
                continue
            phrases, counts = zip(*top_n)
            sns.barplot(x=list(counts), y=list(phrases), ax=axes[i, j], color="steelblue")
            axes[i, j].set_title(f"Top {n}-Grams: {role}")
            axes[i, j].set_xlabel("Frequency")
            axes[i, j].set_ylabel("")

    plt.tight_layout()
    os.makedirs(f"results/{dataset_type}", exist_ok=True)
    fig.savefig(f"results/{dataset_type}/ngram_frequencies.png")
    plt.close(fig)


def process_classification_data(file_path: str) -> pd.DataFrame:
    records: list[dict[str, int | float | str | bool]] = []
    raw_anchors, raw_similars, raw_dissimilars = [], [], []
    
  
    with open(file_path, "r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)

    print("\nProcessing Classification Data...")
    with open(file_path, "r", encoding="utf-8") as f:
        for line_number, line in tqdm(enumerate(f, start=1), total=total_lines, desc="Rows"):
            data = json.loads(line)
        
            anchor = clean_text(data.get("anchor_text", ""))
            if data.get("text_a_is_closer"):
                similar = clean_text(data.get("text_a", ""))
                dissimilar = clean_text(data.get("text_b", ""))
            else:
                similar = clean_text(data.get("text_b", ""))
                dissimilar = clean_text(data.get("text_a", ""))

            if not anchor or not similar or not dissimilar:
                continue
                
            raw_anchors.append(anchor)
            raw_similars.append(similar)
            raw_dissimilars.append(dissimilar)

            # Build record with new metrics
            record = {
                "Anchor_Words": len(anchor.split()),
                "Anchor_Chars": len(anchor),
                "Similar_Words": len(similar.split()),
                "Similar_Chars": len(similar),
                "Dissimilar_Words": len(dissimilar.split()),
                "Dissimilar_Chars": len(dissimilar),
                "Jaccard_Anchor_Similar": calculate_jaccard(anchor, similar),
                "Jaccard_Anchor_Dissimilar": calculate_jaccard(anchor, dissimilar),
                "Is_Text_A_Closer": data.get("text_a_is_closer"),
                "Model_Name": data.get("model_name", "Unknown"),
            }

            if ADVANCED_NLP_AVAILABLE:
                record.update({
                    "NER_Overlap_Similar": calculate_ner_overlap(anchor, similar),
                    "NER_Overlap_Dissimilar": calculate_ner_overlap(anchor, dissimilar),
                    "Anchor_Readability": textstat.flesch_reading_ease(anchor),
                    "Similar_Readability": textstat.flesch_reading_ease(similar),
                    "Dissimilar_Readability": textstat.flesch_reading_ease(dissimilar),
                    "Anchor_Sentiment": TextBlob(anchor).sentiment.polarity,
                    "Similar_Sentiment": TextBlob(similar).sentiment.polarity,
                    "Dissimilar_Sentiment": TextBlob(dissimilar).sentiment.polarity,
                })

            records.append(record)

    df = pd.DataFrame(records)
    df["Diff_Anchor_Similar_Words"] = abs(df["Anchor_Words"] - df["Similar_Words"])
    df["Diff_Anchor_Dissimilar_Words"] = abs(df["Anchor_Words"] - df["Dissimilar_Words"])

    sns.set_theme(style="whitegrid")
    os.makedirs("results/classification", exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Synthetic classification dataset")
    sns.kdeplot(df["Anchor_Words"], fill=True, label="Anchor", ax=axes[0])
    sns.kdeplot(df["Similar_Words"], fill=True, label="Similar", ax=axes[0])
    sns.kdeplot(df["Dissimilar_Words"], fill=True, label="Dissimilar", ax=axes[0])
    axes[0].set_title("Global Word Count Distribution by Role")
    axes[0].set_xlabel("Word Count")
    axes[0].legend()
    sns.kdeplot(df["Diff_Anchor_Similar_Words"], fill=True, label="|Anchor - Similar|", ax=axes[1])
    sns.kdeplot(df["Diff_Anchor_Dissimilar_Words"], fill=True, label="|Anchor - Dissimilar|", ax=axes[1])
    axes[1].set_title("Intra-Example Word Count Differences")
    axes[1].set_xlabel("Absolute Word Count Difference")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig("results/classification/kde_distributions.png")

    fig2, axes2 = plt.subplots(1, 2, figsize=(15, 5))
    fig2.suptitle("Synthetic classification dataset (Histograms)")
    sns.histplot(df["Anchor_Words"], label="Anchor", ax=axes2[0], alpha=0.4, element="step")
    sns.histplot(df["Similar_Words"], label="Similar", ax=axes2[0], alpha=0.4, element="step")
    sns.histplot(df["Dissimilar_Words"], label="Dissimilar", ax=axes2[0], alpha=0.4, element="step")
    axes2[0].set_title("Global Word Count Distribution by Role")
    axes2[0].set_xlabel("Word Count")
    axes2[0].legend()
    sns.histplot(df["Diff_Anchor_Similar_Words"], label="|Anchor - Similar|", ax=axes2[1], alpha=0.4, element="step")
    sns.histplot(df["Diff_Anchor_Dissimilar_Words"], label="|Anchor - Dissimilar|", ax=axes2[1], alpha=0.4, element="step")
    axes2[1].set_title("Intra-Example Word Count Differences")
    axes2[1].set_xlabel("Absolute Word Count Difference")
    axes2[1].legend()
    fig2.tight_layout()
    fig2.savefig("results/classification/histogram_distributions.png")
    
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    fig3.suptitle("Classification: Jaccard Similarity (Word Overlap)")
    sns.kdeplot(df["Jaccard_Anchor_Similar"], fill=True, label="Anchor vs Similar", ax=ax3)
    sns.kdeplot(df["Jaccard_Anchor_Dissimilar"], fill=True, label="Anchor vs Dissimilar", ax=ax3)
    ax3.set_xlabel("Jaccard Similarity Index")
    ax3.set_ylabel("Density")
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig("results/classification/classification_jaccard_distributions.png")

    fig4, axes4 = plt.subplots(1, 2, figsize=(15, 5))
    fig4.suptitle("Classification: Target Variable & Metadata Balance")
    sns.countplot(data=df, x="Is_Text_A_Closer", ax=axes4[0], palette="viridis")
    axes4[0].set_title("Target Variable Balance (text_a_is_closer)")
    axes4[0].set_xlabel("Is Text A Closer?")
    sns.boxplot(data=df, x="Model_Name", y="Anchor_Words", ax=axes4[1], palette="muted")
    axes4[1].set_title("Anchor Word Count by Model Generator")
    axes4[1].set_xlabel("Model Name")
    axes4[1].tick_params(axis='x', rotation=15)
    fig4.tight_layout()
    fig4.savefig("results/classification/metadata_balance.png")

    if ADVANCED_NLP_AVAILABLE:
        fig5, axes5 = plt.subplots(1, 3, figsize=(18, 5))
        fig5.suptitle("Classification: Advanced NLP Diagnostics (NER, Readability, Sentiment)")
        
        # NER Overlap
        sns.kdeplot(df["NER_Overlap_Similar"], fill=True, label="Anchor vs Similar", ax=axes5[0])
        sns.kdeplot(df["NER_Overlap_Dissimilar"], fill=True, label="Anchor vs Dissimilar", ax=axes5[0])
        axes5[0].set_title("Named Entity (Proper Noun) Overlap")
        axes5[0].set_xlabel("NER Jaccard Index")
        axes5[0].legend()

        # Readability
        sns.kdeplot(df["Anchor_Readability"], fill=True, label="Anchor", ax=axes5[1])
        sns.kdeplot(df["Similar_Readability"], fill=True, label="Similar", ax=axes5[1])
        sns.kdeplot(df["Dissimilar_Readability"], fill=True, label="Dissimilar", ax=axes5[1])
        axes5[1].set_title("Flesch Reading Ease")
        axes5[1].set_xlabel("Readability Score (Higher = Easier)")
        axes5[1].legend()

        # Sentiment
        sns.kdeplot(df["Anchor_Sentiment"], fill=True, label="Anchor", ax=axes5[2])
        sns.kdeplot(df["Similar_Sentiment"], fill=True, label="Similar", ax=axes5[2])
        sns.kdeplot(df["Dissimilar_Sentiment"], fill=True, label="Dissimilar", ax=axes5[2])
        axes5[2].set_title("Sentiment Polarity")
        axes5[2].set_xlabel("Sentiment (-1 Negative to 1 Positive)")
        axes5[2].legend()

        fig5.tight_layout()
        fig5.savefig("results/classification/advanced_nlp_diagnostics.png")

    plot_top_ngrams(raw_anchors, raw_similars, raw_dissimilars, "classification")
    return df


def process_contrastive_data(file_path):
    records = []
    raw_anchors, raw_similars, raw_dissimilars = [], [], []
    
    with open(file_path, "r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)

    print("\nProcessing Contrastive Data...")
    with open(file_path, "r", encoding="utf-8") as f:
        for line_number, line in tqdm(enumerate(f, start=1), total=total_lines, desc="Rows"):
            data = json.loads(line)

            # Clean
            anchor = clean_text(data.get("anchor_story", ""))
            similar = clean_text(data.get("similar_story", ""))
            dissimilar = clean_text(data.get("dissimilar_story", ""))

            if not anchor or not similar or not dissimilar:
                continue

            raw_anchors.append(anchor)
            raw_similars.append(similar)
            raw_dissimilars.append(dissimilar)

            record = {
                "Anchor_Words": len(anchor.split()),
                "Anchor_Chars": len(anchor),
                "Similar_Words": len(similar.split()),
                "Similar_Chars": len(similar),
                "Dissimilar_Words": len(dissimilar.split()),
                "Dissimilar_Chars": len(dissimilar),
                "Jaccard_Anchor_Similar": calculate_jaccard(anchor, similar),
                "Jaccard_Anchor_Dissimilar": calculate_jaccard(anchor, dissimilar),
            }

            if ADVANCED_NLP_AVAILABLE:
                record.update({
                    "NER_Overlap_Similar": calculate_ner_overlap(anchor, similar),
                    "NER_Overlap_Dissimilar": calculate_ner_overlap(anchor, dissimilar),
                    "Anchor_Readability": textstat.flesch_reading_ease(anchor),
                    "Similar_Readability": textstat.flesch_reading_ease(similar),
                    "Dissimilar_Readability": textstat.flesch_reading_ease(dissimilar),
                    "Anchor_Sentiment": TextBlob(anchor).sentiment.polarity,
                    "Similar_Sentiment": TextBlob(similar).sentiment.polarity,
                    "Dissimilar_Sentiment": TextBlob(dissimilar).sentiment.polarity,
                })

            records.append(record)

    df = pd.DataFrame(records)
    df["Diff_Anchor_Similar_Words"] = abs(df["Anchor_Words"] - df["Similar_Words"])
    df["Diff_Anchor_Dissimilar_Words"] = abs(df["Anchor_Words"] - df["Dissimilar_Words"])

    sns.set_theme(style="whitegrid")
    os.makedirs("results/contrastive", exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Synthetic contrastive dataset")
    sns.kdeplot(df["Anchor_Words"], fill=True, label="Anchor", ax=axes[0])
    sns.kdeplot(df["Similar_Words"], fill=True, label="Similar", ax=axes[0])
    sns.kdeplot(df["Dissimilar_Words"], fill=True, label="Dissimilar", ax=axes[0])
    axes[0].set_title("Global Word Count Distribution by Role")
    axes[0].set_xlabel("Word Count")
    axes[0].legend()
    sns.kdeplot(df["Diff_Anchor_Similar_Words"], fill=True, label="|Anchor - Similar|", ax=axes[1])
    sns.kdeplot(df["Diff_Anchor_Dissimilar_Words"], fill=True, label="|Anchor - Dissimilar|", ax=axes[1])
    axes[1].set_title("Intra-Example Word Count Differences")
    axes[1].set_xlabel("Absolute Word Count Difference")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig("results/contrastive/contrastive_kde_distributions.png")

    fig2, axes2 = plt.subplots(1, 2, figsize=(15, 5))
    fig2.suptitle("Synthetic contrastive dataset (Histograms)")
    sns.histplot(df["Anchor_Words"], label="Anchor", ax=axes2[0], alpha=0.4, element="step")
    sns.histplot(df["Similar_Words"], label="Similar", ax=axes2[0], alpha=0.4, element="step")
    sns.histplot(df["Dissimilar_Words"], label="Dissimilar", ax=axes2[0], alpha=0.4, element="step")
    axes2[0].set_title("Global Word Count Distribution by Role")
    axes2[0].set_xlabel("Word Count")
    axes2[0].legend()
    sns.histplot(df["Diff_Anchor_Similar_Words"], label="|Anchor - Similar|", ax=axes2[1], alpha=0.4, element="step")
    sns.histplot(df["Diff_Anchor_Dissimilar_Words"], label="|Anchor - Dissimilar|", ax=axes2[1], alpha=0.4, element="step")
    axes2[1].set_title("Intra-Example Word Count Differences")
    axes2[1].set_xlabel("Absolute Word Count Difference")
    axes2[1].legend()
    fig2.tight_layout()
    fig2.savefig("results/contrastive/contrastive_histogram_distributions.png")

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    fig3.suptitle("Contrastive: Jaccard Similarity (Word Overlap)")
    sns.kdeplot(df["Jaccard_Anchor_Similar"], fill=True, label="Anchor vs Similar", ax=ax3)
    sns.kdeplot(df["Jaccard_Anchor_Dissimilar"], fill=True, label="Anchor vs Dissimilar", ax=ax3)
    ax3.set_xlabel("Jaccard Similarity Index")
    ax3.set_ylabel("Density")
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig("results/contrastive/contrastive_jaccard_distributions.png")

    if ADVANCED_NLP_AVAILABLE:
        fig5, axes5 = plt.subplots(1, 3, figsize=(18, 5))
        fig5.suptitle("Contrastive: Advanced NLP Diagnostics (NER, Readability, Sentiment)")
        
        # NER Overlap
        sns.kdeplot(df["NER_Overlap_Similar"], fill=True, label="Anchor vs Similar", ax=axes5[0])
        sns.kdeplot(df["NER_Overlap_Dissimilar"], fill=True, label="Anchor vs Dissimilar", ax=axes5[0])
        axes5[0].set_title("Named Entity (Proper Noun) Overlap")
        axes5[0].set_xlabel("NER Jaccard Index")
        axes5[0].legend()

        # Readability
        sns.kdeplot(df["Anchor_Readability"], fill=True, label="Anchor", ax=axes5[1])
        sns.kdeplot(df["Similar_Readability"], fill=True, label="Similar", ax=axes5[1])
        sns.kdeplot(df["Dissimilar_Readability"], fill=True, label="Dissimilar", ax=axes5[1])
        axes5[1].set_title("Flesch Reading Ease")
        axes5[1].set_xlabel("Readability Score (Higher = Easier)")
        axes5[1].legend()

        # Sentiment
        sns.kdeplot(df["Anchor_Sentiment"], fill=True, label="Anchor", ax=axes5[2])
        sns.kdeplot(df["Similar_Sentiment"], fill=True, label="Similar", ax=axes5[2])
        sns.kdeplot(df["Dissimilar_Sentiment"], fill=True, label="Dissimilar", ax=axes5[2])
        axes5[2].set_title("Sentiment Polarity")
        axes5[2].set_xlabel("Sentiment (-1 Negative to 1 Positive)")
        axes5[2].legend()

        fig5.tight_layout()
        fig5.savefig("results/contrastive/advanced_nlp_diagnostics.png")

    plot_top_ngrams(raw_anchors, raw_similars, raw_dissimilars, "contrastive")
    return df


def plot_baseline_embeddings(file_path: str, dataset_type: str, n_samples: int = 150):
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.decomposition import PCA
        from sklearn.metrics.pairwise import cosine_similarity # Added for Cosine Sim
    except ImportError:
        print("\n[!] Skipping baseline projections. To enable, run:")
        print("    pip install sentence-transformers scikit-learn\n")
        return

    print(f"Computing baseline embeddings & Cosine Similarity for {dataset_type} (First {n_samples} samples)...")
    
    anchors, similars, dissimilars = [], [], []
    
    with open(file_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_samples:
                break
            data = json.loads(line)
            
            if dataset_type == "classification":
                a = clean_text(data.get("anchor_text", ""))
                if data.get("text_a_is_closer"):
                    s = clean_text(data.get("text_a", ""))
                    d = clean_text(data.get("text_b", ""))
                else:
                    s = clean_text(data.get("text_b", ""))
                    d = clean_text(data.get("text_a", ""))
            else:
                a = clean_text(data.get("anchor_story", ""))
                s = clean_text(data.get("similar_story", ""))
                d = clean_text(data.get("dissimilar_story", ""))
                
            if a and s and d:
                anchors.append(a)
                similars.append(s)
                dissimilars.append(d)

    if not anchors:
        return

    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    emb_a = model.encode(anchors)
    emb_s = model.encode(similars)
    emb_d = model.encode(dissimilars)

    sim_scores_pos = [cosine_similarity([emb_a[i]], [emb_s[i]])[0][0] for i in range(len(anchors))]
    sim_scores_neg = [cosine_similarity([emb_a[i]], [emb_d[i]])[0][0] for i in range(len(anchors))]

    fig_sim, ax_sim = plt.subplots(figsize=(8, 5))
    fig_sim.suptitle(f"Baseline Semantic Task Difficulty ({dataset_type.capitalize()})")
    sns.kdeplot(sim_scores_pos, fill=True, label="Anchor vs Similar", ax=ax_sim)
    sns.kdeplot(sim_scores_neg, fill=True, label="Anchor vs Dissimilar", ax=ax_sim)
    ax_sim.set_xlabel("Cosine Similarity (all-MiniLM-L6-v2)")
    ax_sim.set_ylabel("Density")
    ax_sim.legend()
    fig_sim.tight_layout()
    os.makedirs(f"results/{dataset_type}", exist_ok=True)
    fig_sim.savefig(f"results/{dataset_type}/baseline_cosine_similarity.png")
    plt.close(fig_sim)


    all_embs = np.vstack([emb_a, emb_s, emb_d])
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(all_embs)

    n = len(anchors)
    pca_a = reduced[0:n]
    pca_s = reduced[n:2*n]
    pca_d = reduced[2*n:3*n]

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle(f"Baseline Embedding PCA ({dataset_type.capitalize()})", fontsize=14)
    ax.scatter(pca_a[:, 0], pca_a[:, 1], label="Anchor", alpha=0.7, marker="o", edgecolors='k', s=60)
    ax.scatter(pca_s[:, 0], pca_s[:, 1], label="Similar", alpha=0.7, marker="^", edgecolors='k', s=60)
    ax.scatter(pca_d[:, 0], pca_d[:, 1], label="Dissimilar", alpha=0.5, marker="x", s=40)

    for i in range(min(50, n)):
        ax.plot([pca_a[i, 0], pca_s[i, 0]], [pca_a[i, 1], pca_s[i, 1]], 'k-', alpha=0.15)

    ax.set_title("Off-the-shelf Model: all-MiniLM-L6-v2", fontsize=10)
    ax.legend()
    fig.savefig(f"results/{dataset_type}/baseline_embeddings_pca.png")
    plt.close(fig)


df_classification = process_classification_data(file_path=CLASSIFICATION_DATA)
df_contra = process_contrastive_data(file_path=CONTRASTIVE_DATA)

print(df_classification[["Jaccard_Anchor_Similar", "Jaccard_Anchor_Dissimilar"]].describe())

print(df_contra[["Jaccard_Anchor_Similar", "Jaccard_Anchor_Dissimilar"]].describe())

plot_baseline_embeddings(CLASSIFICATION_DATA, "classification", n_samples=150)
plot_baseline_embeddings(CONTRASTIVE_DATA, "contrastive", n_samples=150)
