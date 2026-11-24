from src.data.loader import load_laptop_train


def validate_dataset():
    df = load_laptop_train()

    errors = []

    for index, row in df.iterrows():
        sentence = row["Sentence"]
        aspect = row["Aspect Term"]
        start = int(row["from"])
        end = int(row["to"])

        # Check missing values
        if not isinstance(sentence, str) or not isinstance(aspect, str):
            errors.append((index, "Missing sentence or aspect"))
            continue

        # Check aspect positions
        if start < 0 or end > len(sentence) or start >= end:
            errors.append((index, "Invalid aspect positions"))
            continue

        # Check whether annotated aspect matches sentence substring
        extracted_aspect = sentence[start:end]

        if extracted_aspect != aspect:
            errors.append(
                (index, f"Mismatch: expected '{aspect}', got '{extracted_aspect}'")
            )

    print("Total annotations:", len(df))
    print("Validation errors:", len(errors))

    if errors:
        print("\nFirst 10 errors:")
        for error in errors[:10]:
            print(error)
    else:
        print("All annotations passed validation.")


if __name__ == "__main__":
    validate_dataset()
