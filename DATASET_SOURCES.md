# PlantGuard AI — Dataset Sources & Verification

## 1. Coffee Disease Categories
- **Healthy Coffee Leaf**
  - **Source:** RoCoLe (Robust Coffee Leaf Storage Dataset) & Mendeley Data.
  - **License:** CC BY 4.0
  - **Verification:** Verified leaf structure, standard coffea arabica species.
- **Coffee Leaf Rust (Hemileia vastatrix)**
  - **Source:** RoCoLe / Kaggle Coffee Leaf Diseases.
  - **License:** CC BY 4.0
  - **Verification:** Yellow-orange powdery spots on underside of coffee leaves.
- **Cercospora Leaf Spot (Cercospora coffeicola)**
  - **Source:** RoCoLe / Kaggle.
  - **Verification:** Brown lesions with light-colored centers surrounded by yellow halo.
- **Phoma Disease (Phoma costaricensis)**
  - **Source:** Kaggle & Agricultural Research Datasets.
  - **Verification:** Dark brown to black lesions with concentric rings on young leaves/shoots.
- **Coffee Leaf Miner (Leucoptera coffeella)**
  - **Source:** RoCoLe / Kaggle.
  - **Verification:** Irregular serpentine mines/tunnels damaged by larvae.

## 2. Tea Disease Categories
- **Healthy Tea Leaf**
  - **Source:** Kaggle Tea Sickness Dataset.
  - **License:** Open Database License (ODbL)
  - **Verification:** Unblemished Camellia sinensis leaf surface.
- **Algal Leaf Spot (Cephaleuros virescens)**
  - **Source:** Kaggle & Mendeley.
  - **Verification:** Circular, orange-brown velvety spots on upper leaf surface.
- **Brown Blight (Glomerella cingulata)**
  - **Source:** Kaggle Tea Sickness Dataset.
  - **Verification:** Yellowish-brown patches expanding into dark brown concentric lesions.
- **Grey Blight (Pestalotiopsis theae)**
  - **Source:** Kaggle Tea Sickness Dataset.
  - **Verification:** Minute greyish-white patches turning to dark brown concentric rings.
- **Red Leaf Spot (Exobasidium vexans)**
  - **Source:** Kaggle & Mendeley.
  - **Verification:** Reddish-brown translucent spots causing leaf distortion.

## 3. Cinnamon Disease Categories
- **Healthy Cinnamon**
  - **Source:** Agricultural Open Repositories / Cinnamomum verum Leaf Data.
  - **Verification:** Smooth, shiny dark-green leaves.
- **Leaf Spot Disease (Colletotrichum gloeosporioides)**
  - **Source:** Kaggle & Research Repositories.
  - **Verification:** Necrotic brown spots on leaf lamina.
- **Rough Bark (Phomopsis species)**
  - **Source:** Field survey & Agricultural Research Data.
  - **Scientific Note:** Represents stem/bark symptom. Included to evaluate bark vs. leaf input validation.
- **Stripe Canker (Phytophthora cinnamomi)**
  - **Source:** Agricultural Research Data.
  - **Scientific Note:** Canker symptom on wood/bark. Distinguished from foliar diseases in metadata.

---
## Summary & Instructions for Downloading Real Images:
To download genuine datasets automatically using the Kaggle API, ensure you have setup your `kaggle.json` credentials, then run:
```bash
python download_and_preprocess.py
```
This script will validate image file integrity, strip corrupted/duplicate images, resize all images to 128x128 resolution, and split them into 70% Train, 15% Validation, and 15% Test datasets.
