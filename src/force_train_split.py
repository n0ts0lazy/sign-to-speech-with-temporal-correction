"""Recreate V1's random per-class split without moving shared source images."""
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .v1_paths import ASL, LABELED
else:
    from v1_paths import ASL, LABELED


def main():
    source = ASL / "asl_alphabet_train" / "asl_alphabet_train"
    if LABELED.exists():
        raise FileExistsError(f"Preserving the existing V1 split at {LABELED}")
    classes = sorted(folder for folder in source.iterdir() if folder.is_dir())
    if not classes:
        raise ValueError(f"No image classes found in {source}")

    LABELED.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LABELED.parent) as temporary:
        split = Path(temporary) / "labeled"
        for folder in classes:
            images = list(folder.glob("*.jpg"))
            if len(images) < 2:
                raise ValueError(f"Too few images in {folder}")
            random.shuffle(images)
            count = max(1, int(len(images) * 0.1))
            for group, subset in (("val", images[:count]), ("train", images[count:])):
                target = split / group / folder.name
                target.mkdir(parents=True)
                for image in subset:
                    shutil.copy2(image, target / image.name)
        split.rename(LABELED)
    print(f"Created V1 training and validation folders in {LABELED}")


if __name__ == "__main__":
    main()
