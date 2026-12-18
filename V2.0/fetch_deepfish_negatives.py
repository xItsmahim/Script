import tarfile
import urllib.request
from pathlib import Path
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
NEG_ROOT = SCRIPT_DIR / "external_real_underwater_negatives"
FISH_DIR = NEG_ROOT / "non_hilsa_fish"
EMPTY_DIR = NEG_ROOT / "empty_murky_habitats"

# Official byte-identical Hugging Face mirror of DeepFish (Saleh et al., 2020; CC BY 4.0)
DEEPFISH_TAR_URL = "https://huggingface.co/datasets/Alzayats/DeepFish/resolve/main/DeepFish.tar"

TARGET_PER_CLASS = 200   # 200 non-Hilsa underwater fish + 200 empty murky underwater frames
MAX_PER_HABITAT = 25     # Cap per habitat to force diversity across 8+ distinct habitats
FRAME_STRIDE = 8         # Keep 1 of every 8 frames to prevent consecutive-frame duplication


def main() -> None:
    FISH_DIR.mkdir(parents=True, exist_ok=True)
    EMPTY_DIR.mkdir(parents=True, exist_ok=True)

    counts = {"valid": 0, "empty": 0}
    hab_counts: dict[tuple[str, str], int] = {}
    seen_counts: dict[tuple[str, str], int] = {}
    manifest = []

    print("Streaming real underwater negative controls from Alzayats/DeepFish (CC BY 4.0)...")
    print(f"Target: {TARGET_PER_CLASS} non-Hilsa fish + {TARGET_PER_CLASS} empty murky habitats.\n")

    req = urllib.request.Request(DEEPFISH_TAR_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        with tarfile.open(fileobj=resp, mode="r|") as tf:
            for member in tf:
                if not member.isfile():
                    continue

                parts = member.name.replace("\\", "/").split("/")
                if "Classification" not in parts:
                    continue
                c_idx = parts.index("Classification")
                if len(parts) < c_idx + 4:
                    continue

                habitat_id = parts[c_idx + 1]
                category = parts[c_idx + 2]  # "valid" = non-Hilsa fish, "empty" = empty underwater habitat
                filename = parts[c_idx + 3]

                if category not in ("valid", "empty"):
                    continue
                if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                if counts[category] >= TARGET_PER_CLASS:
                    continue

                key = (habitat_id, category)
                if hab_counts.get(key, 0) >= MAX_PER_HABITAT:
                    continue

                seen_counts[key] = seen_counts.get(key, 0) + 1
                if (seen_counts[key] - 1) % FRAME_STRIDE != 0:
                    continue

                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                img_bytes = fobj.read()

                out_dir = FISH_DIR if category == "valid" else EMPTY_DIR
                out_path = out_dir / filename
                out_path.write_bytes(img_bytes)

                counts[category] += 1
                hab_counts[key] = hab_counts.get(key, 0) + 1
                manifest.append({
                    "Saved_Folder": out_dir.name,
                    "Filename": filename,
                    "DeepFish_Habitat_ID": habitat_id,
                    "Original_Category": category,
                    "Archive_Path": member.name,
                    "Source_Dataset": "DeepFish (Saleh et al., 2020, Scientific Reports)",
                    "DOI": "10.1038/s41598-020-71639-x",
                    "License": "CC BY 4.0",
                })

                total_saved = counts["valid"] + counts["empty"]
                if total_saved % 25 == 0:
                    print(
                        f"  Saved {total_saved}/{2 * TARGET_PER_CLASS} "
                        f"(non_hilsa_fish={counts['valid']}, empty_murky={counts['empty']}, "
                        f"habitats={len({h for h, _ in hab_counts})})"
                    )

                if counts["valid"] >= TARGET_PER_CLASS and counts["empty"] >= TARGET_PER_CLASS:
                    break

    manifest_csv = NEG_ROOT / "deepfish_provenance_manifest.csv"
    pd.DataFrame(manifest).to_csv(manifest_csv, index=False)

    print("\n=== DONE ===")
    print(f"Non-Hilsa Fish Images : {counts['valid']} -> {FISH_DIR}")
    print(f"Empty Murky Habitats  : {counts['empty']} -> {EMPTY_DIR}")
    print(f"Provenance Manifest   : {manifest_csv}")


if __name__ == "__main__":
    main()