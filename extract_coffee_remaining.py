import os
import io
import urllib.request
from PIL import Image
import pyarrow.parquet as pq

BASE_DIR = r"D:\Plantguard-main"
DATASET_DIR = os.path.join(BASE_DIR, "PlantGuard_Dataset")

coffee_mapping = {
    2: 'Coffee__Leaf_rust',
    3: 'Coffee__Miner'
}
counts = {cls: 0 for cls in coffee_mapping.values()}
TARGET_COUNT = 200

# Try train-00001 and train-00002
for part in ['train-00001-of-00004.parquet', 'train-00002-of-00004.parquet']:
    if all(c >= TARGET_COUNT for c in counts.values()):
        break
    url = f"https://huggingface.co/datasets/Project-AgML/arabica_coffee_leaf_disease_classification/resolve/main/data/{part}"
    dest = os.path.join(BASE_DIR, f"temp_{part}")
    print(f"\nDownloading {part}...")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as resp, open(dest, 'wb') as f:
        total = int(resp.headers.get('Content-Length', 0))
        dl = 0
        chunk = 1024 * 1024
        while True:
            c = resp.read(chunk)
            if not c:
                break
            f.write(c)
            dl += len(c)
            if total > 0:
                print(f"\r  {dl/(1024*1024):.1f}/{total/(1024*1024):.1f} MB ({(dl/total)*100:.1f}%)", end="")
    print("\nReading parquet...")
    pf = pq.ParquetFile(dest)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg)
        labels = tbl['label'].to_pylist()
        images = tbl['image']
        for i in range(len(tbl)):
            lbl = labels[i]
            if lbl in coffee_mapping:
                cls_name = coffee_mapping[lbl]
                if counts[cls_name] < TARGET_COUNT:
                    img_dict = images[i].as_py()
                    img_bytes = img_dict['bytes']
                    dest_dir = os.path.join(DATASET_DIR, cls_name)
                    os.makedirs(dest_dir, exist_ok=True)
                    try:
                        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
                        img = img.resize((128, 128), Image.Resampling.LANCZOS)
                        img.save(os.path.join(dest_dir, f"coffee_{cls_name}_{counts[cls_name]:04d}.jpg"), "JPEG", quality=92)
                        counts[cls_name] += 1
                    except Exception as e:
                        pass
        print(f"  RG {rg+1}/{pf.num_row_groups}: {counts}")
        if all(c >= TARGET_COUNT for c in counts.values()):
            break
    if os.path.exists(dest):
        try:
            os.remove(dest)
        except:
            pass

print("\nFinal coffee remaining counts:", counts)
