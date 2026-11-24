import pandas as pd

INPUT_FILE = "artifacts/crf_phase_b_errors.csv"
OUTPUT_FILE = "artifacts/crf_phase_b_boundary_errors.csv"

df = pd.read_csv(INPUT_FILE)

pairs = []

for sentence_id, group in df.groupby("sentence_id"):

    fps = group[group["error_type"] == "false_positive"]
    fns = group[group["error_type"] == "false_negative"]

    candidates = []

    for _, fp in fps.iterrows():
        for _, fn in fns.iterrows():

            intersection = max(
                0,
                min(fp["predicted_end"], fn["gold_end"])
                - max(fp["predicted_start"], fn["gold_start"])
            )

            if intersection == 0:
                continue

            union = (
                max(fp["predicted_end"], fn["gold_end"])
                - min(fp["predicted_start"], fn["gold_start"])
            )

            candidates.append((
                intersection / union,
                fp,
                fn,
            ))

    candidates.sort(key=lambda item: item[0], reverse=True)

    used_fp = set()
    used_fn = set()

    for iou, fp, fn in candidates:

        if fp.name in used_fp or fn.name in used_fn:
            continue

        used_fp.add(fp.name)
        used_fn.add(fn.name)

        gold_start = int(fn["gold_start"])
        gold_end = int(fn["gold_end"])

        pred_start = int(fp["predicted_start"])
        pred_end = int(fp["predicted_end"])

        # Identify the direction of each boundary error.
        if pred_start > gold_start:
            start_error = "missing_prefix"
        elif pred_start < gold_start:
            start_error = "extra_prefix"
        else:
            start_error = "correct"

        if pred_end < gold_end:
            end_error = "missing_suffix"
        elif pred_end > gold_end:
            end_error = "extra_suffix"
        else:
            end_error = "correct"

        changed_boundaries = sum([
            start_error != "correct",
            end_error != "correct",
        ])

        if changed_boundaries == 1:
            category = "single_boundary_error"
        else:
            category = "both_boundary_error"

        pairs.append({
            "sentence_id": sentence_id,
            "gold_aspect": fn["gold_aspect"],
            "predicted_aspect": fp["predicted_aspect"],
            "gold_start": gold_start,
            "gold_end": gold_end,
            "predicted_start": pred_start,
            "predicted_end": pred_end,
            "start_error": start_error,
            "end_error": end_error,
            "category": category,
            "IoU": round(iou, 3),
        })

pairs_df = pd.DataFrame(pairs)

print("\nBOUNDARY ERROR CATEGORIZATION")
print("=" * 55)

print("Matched pairs:", len(pairs_df))

if pairs_df.empty:
    print("No overlapping error pairs found.")
    raise SystemExit(0)

print("\nMain categories:")
print(pairs_df["category"].value_counts().to_string())

print("\nStart boundary errors:")
print(
    pairs_df["start_error"]
    .value_counts()
    .to_string()
)

print("\nEnd boundary errors:")
print(
    pairs_df["end_error"]
    .value_counts()
    .to_string()
)

print("\nCombined error patterns:")
patterns = (
    pairs_df.groupby(["start_error", "end_error"])
    .size()
    .sort_values(ascending=False)
)
print(patterns.to_string())

print("\nLow-overlap pairs (IoU <= 0.25):")
print(
    pairs_df[pairs_df["IoU"] <= 0.25][
        ["gold_aspect", "predicted_aspect", "IoU"]
    ].to_string(index=False)
)

pairs_df.to_csv(OUTPUT_FILE, index=False)

print(f"\nSaved: {OUTPUT_FILE}")
