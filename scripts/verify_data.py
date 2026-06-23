"""Verify MVTec AD dataset is correctly downloaded."""
from pathlib import Path

DATA_ROOT = Path("data/mvtec_anomaly_detection")
CATEGORIES = ["bottle", "hazelnut", "metal_nut"]

for cat in CATEGORIES:
    cat_path = DATA_ROOT / cat
    if not cat_path.exists():
        print(f"  MISSING: {cat}")
        continue

    train_good = list((cat_path / "train" / "good").glob("*.png"))
    test_dirs = [d.name for d in (cat_path / "test").iterdir() if d.is_dir()]
    test_good = list((cat_path / "test" / "good").glob("*.png"))
    test_defect = sum(
        len(list((cat_path / "test" / d).glob("*.png")))
        for d in test_dirs if d != "good"
    )
    gt_dirs = [d.name for d in (cat_path / "ground_truth").iterdir() if d.is_dir()]

    print(f"\n  {cat.upper()}")
    print(f"    Train (good):    {len(train_good)} images")
    print(f"    Test (good):     {len(test_good)} images")
    print(f"    Test (defect):   {test_defect} images")
    print(f"    Defect types:    {[d for d in test_dirs if d != 'good']}")
    print(f"    Ground truth:    {gt_dirs}")

print("\n  Dataset verification complete.")
