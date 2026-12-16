"""
Course: Information Retrieval and Data Mining (42001) - HIT
Assignment: Final Project - Part A, Task 2, Section 4 (Histograms & Tail Analysis)

Description:
    Loads the saved Step 3 processed results (`step3_results.json`), plots
    exact per-n histograms (number of documents with exactly n unique words)
    for 'title' and 'abstract', and prints clean Lowest/Highest tail tables.
"""

import json
import os
import matplotlib.pyplot as plt
import pandas as pd

STEP3_OUTPUT_FILE = "step3_results.json"

# Print all columns without truncation and widen output width for readable console tables
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)


def plot_histogram_and_tails(df, field_name, tail_n=5):
    """
    Plots an exact per-integer unique-word histogram for a given corpus field
    and prints summary statistics alongside the lowest and highest tail records.
    """
    output_img = f"histogram_{field_name}_step3.png"
    max_val = int(df["unique_count"].max()) if not df.empty else 0

    # Use integer-aligned bin edges so each bar corresponds to an exact unique-word count n
    plt.figure(figsize=(11, 5))
    plt.hist(
        df["unique_count"],
        bins=range(0, max_val + 2),
        align="left",
        edgecolor="black" if field_name == "title" else "none",
    )
    plt.title(f"Histogram of Unique Words per Document ({field_name} - Step 3)")
    plt.xlabel("Number of Unique Words in Document (n)")
    plt.ylabel("Number of Documents")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_img, dpi=300)
    plt.close()

    zero_docs = int((df["unique_count"] == 0).sum())
    print(
        f"=== [{field_name}] Saved {output_img} | "
        f"min={df['unique_count'].min()} | "
        f"median={df['unique_count'].median():.1f} | "
        f"mean={df['unique_count'].mean():.2f} | "
        f"max={max_val} | empty(n=0)={zero_docs} ==="
    )

    sorted_df = df.sort_values(by="unique_count", ascending=True)
    # Exclude empty (n=0) records when inspecting the lowest tail if empty docs exist
    lowest_df = (
        sorted_df[sorted_df["unique_count"] > 0].head(tail_n)
        if zero_docs > 0
        else sorted_df.head(tail_n)
    )
    # Reverse the top tail slice so the highest unique-word count appears first
    highest_df = sorted_df.tail(tail_n).iloc[::-1]

    def format_table(sub_df):
        """Formats pre/post-MeSH counts, added MeSH keys, and a raw text snippet."""
        out = pd.DataFrame({
            "Doc ID": sub_df["doc_id"],
            "Unique": sub_df["unique_count"],
            "Before MeSH": sub_df["unique_before_mesh"],
            "+MeSH": sub_df["added_unique_by_mesh"],
            "MeSH Terms": sub_df["mesh_synonyms_added"].apply(
                lambda d: ", ".join(d.keys()) if d else "None"
            ),
            "Text": sub_df["raw_text"].apply(
                lambda t: (t[:70] + "...") if len(t) > 70 else t
            ),
        })
        return out.to_string(index=False)

    label_low = f"Lowest {tail_n}" + (" (non-empty)" if zero_docs > 0 else "")
    print(f"\n[{field_name}] {label_low}:")
    print(format_table(lowest_df))

    print(f"\n[{field_name}] Highest {tail_n}:")
    print(format_table(highest_df))
    print("-" * 80 + "\n")


if __name__ == "__main__":
    if not os.path.exists(STEP3_OUTPUT_FILE):
        raise FileNotFoundError(
            f"'{STEP3_OUTPUT_FILE}' not found. Please run text_proccesing3.py first."
        )

    with open(STEP3_OUTPUT_FILE, "r", encoding="utf-8") as f:
        saved_results = json.load(f)

    for field in ["title", "abstract"]:
        df_field = pd.DataFrame(saved_results[field])
        plot_histogram_and_tails(df_field, field, tail_n=5)

        # Inspect the distribution of very short/empty abstracts (<= 10 unique words)
        if field == "abstract":
            low_abstract = df_field[df_field["unique_count"] <= 10]
            print(f"Abstract docs with <= 10 unique words: {len(low_abstract)}")
            print(low_abstract["unique_count"].value_counts().sort_index())
            print()