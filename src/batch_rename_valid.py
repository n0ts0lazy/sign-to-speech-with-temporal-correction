"""Optional V1 step that adds the original test examples to validation."""
import shutil

if __package__:
    from .v1_paths import ASL, LABELED
else:
    from v1_paths import ASL, LABELED


def main():
    source = ASL / "asl_alphabet_test" / "asl_alphabet_test"
    validation = LABELED / "val"
    if not validation.is_dir():
        raise FileNotFoundError("Prepare the image split with force_train_split.py first.")
    for image in source.glob("*_test.jpg"):
        label = image.stem.split("_")[0]
        target = validation / label / f"{label}00.jpg"
        if not target.exists():
            shutil.copy2(image, target)


if __name__ == "__main__":
    main()
