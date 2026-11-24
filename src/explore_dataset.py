import pandas as pd

# Load dataset
dataset_path = "data/raw/Laptop_Train_v2.csv"
df = pd.read_csv(dataset_path)

print("\n========== DATASET OVERVIEW ==========")

print("Total annotation rows:", len(df))
print("Unique sentence IDs:", df["id"].nunique())
print("Unique sentence texts:", df["Sentence"].nunique())
print("Unique aspect terms:", df["Aspect Term"].nunique())

print("\n========== ASPECT FREQUENCY ==========")

print(df["Aspect Term"].value_counts().head(20))

print("\n========== SENTIMENT DISTRIBUTION ==========")

print(df["polarity"].value_counts())

print("\n========== DUPLICATE RECORDS ==========")

print("Duplicate complete rows:", df.duplicated().sum())

print("\n========== ASPECT POSITION VALIDATION ==========")

# Check whether the annotated aspect matches its
# actual position inside the original sentence.
df["position_valid"] = df.apply(
    lambda row: (row["Sentence"][row["from"] : row["to"]] == row["Aspect Term"]), axis=1
)

print("Valid aspect positions:", df["position_valid"].sum())
print("Invalid aspect positions:", (~df["position_valid"]).sum())

# Display examples if any positions are incorrect.
invalid_rows = df[~df["position_valid"]]

if not invalid_rows.empty:
    print("\nFirst 10 invalid annotations:")
    print(
        invalid_rows[["Sentence", "Aspect Term", "from", "to"]]
        .head(10)
        .to_string(index=False)
    )

print("\n========== ANALYSIS COMPLETE ==========")

print("\n========== SENTENCE-LEVEL ANALYSIS ==========")

# Count how many aspect annotations belong to each sentence ID.
aspect_counts = df.groupby("id").size()

print("Sentences with one aspect:", (aspect_counts == 1).sum())
print("Sentences with multiple aspects:", (aspect_counts > 1).sum())
print("Maximum aspects in one sentence:", aspect_counts.max())

# Check whether one sentence ID maps to multiple text values.
texts_per_id = df.groupby("id")["Sentence"].nunique()

print(
    "IDs associated with multiple sentence texts:",
    (texts_per_id > 1).sum()
)

# Investigate identical sentence text stored under different IDs.
duplicate_texts = df[
    df["Sentence"].duplicated(keep=False)
].sort_values("Sentence")

print(
    "Rows belonging to repeated sentence texts:",
    len(duplicate_texts)
)

if not duplicate_texts.empty:
    print("\nExamples of repeated sentence texts:")
    print(
        duplicate_texts[
            ["id", "Sentence", "Aspect Term", "polarity"]
        ].head(10).to_string(index=False)
    )

# Show one example containing multiple aspects.
multi_aspect_ids = aspect_counts[aspect_counts > 1].index

if len(multi_aspect_ids) > 0:
    example_id = multi_aspect_ids[0]
    example = df[df["id"] == example_id]

    print("\nExample sentence with multiple aspects:")
    print("Sentence:", example["Sentence"].iloc[0])
    print(
        example[["Aspect Term", "polarity", "from", "to"]]
        .to_string(index=False)
    )

print("\n========== DUPLICATE SENTENCE INVESTIGATION ==========")

# Count unique IDs associated with each sentence text.
text_id_counts = df.groupby("Sentence")["id"].nunique()

# Find sentence texts associated with multiple IDs.
same_text_different_ids = text_id_counts[text_id_counts > 1]

print("Sentence texts associated with multiple IDs:", len(same_text_different_ids))

print("Total extra IDs:", (same_text_different_ids - 1).sum())

if not same_text_different_ids.empty:
    print("\nExamples:")

    repeated_texts = same_text_different_ids.index[:5]

    for sentence in repeated_texts:
        rows = df[df["Sentence"] == sentence]

        print("\nSentence:", sentence)
        print("IDs:", rows["id"].unique().tolist())
        print(rows[["Aspect Term", "polarity"]].to_string(index=False))
