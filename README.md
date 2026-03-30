# AI-Powered Image Retrieval with Vector Databases

End-to-end image retrieval system organized into reusable Python modules. The project trains a transfer-learning image model on Caltech101, extracts 128-dimensional embeddings, indexes them with FAISS, evaluates retrieval quality, visualizes the learned feature space with PCA/t-SNE, and exposes the workflow through a Streamlit app. The repository includes the trained checkpoint and retrieval artifacts, but a local Caltech101 dataset or archive is still required to retrain the model or render retrieved images.

## Repository Layout

```text
AI-Powered Image Retrieval With Vector Databases/
|-- app/
|   |-- Home.py
|   `-- pages/
|       |-- 1_Upload_Image.py
|       `-- 2_Retrieve_Similar_Images.py
|-- artifacts/
|   |-- checkpoints/
|   |   `-- best_model.pth
|   `-- retrieval/
|       |-- embeddings.npy
|       |-- evaluation.json
|       |-- faiss.index
|       |-- ids.npy
|       |-- labels.npy
|       |-- metadata.json
|       `-- visualizations/
|           |-- pca_embedding_plot.png
|           `-- tsne_embedding_plot.png
|-- data/
|-- docker/
|   `-- Dockerfile
|-- image_retrieval/
|   |-- data/
|   |-- models/
|   |-- retrieval/
|   |-- training/
|   |-- utils/
|   `-- vector_db/
|-- notebooks/
|   `-- README.md
|-- .gitignore
|-- Dockerfile
|-- instructions.md
|-- README.md
`-- requirements.txt
```


## What the Project Includes

- Caltech101 dataset loading with train/validation split
- data augmentation for training
- transfer learning with pretrained ResNet18
- 128-dimensional embedding generation
- FAISS vector index for top-k similarity search
- retrieval metrics: Precision@K, Recall@K, F1@K, Top-K Accuracy
- embedding visualization with PCA and t-SNE
- Streamlit UI for upload, retrieval, and PCA exploration
- Docker packaging for local deployment

## End-to-End Pipeline

1. Load and preprocess Caltech101 images.
2. Train a transfer-learning classifier + embedding model.
3. Extract 128-dimensional embeddings for indexed images.
4. Store embeddings and metadata in a FAISS index.
5. Query with an uploaded image and retrieve top-k similar images.
6. Evaluate retrieval performance with ranking metrics.
7. Visualize embedding clusters with PCA/t-SNE.

## Local Setup

### 1. Install dependencies

```bash
python -m venv .venv
. .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Prepare the dataset

The project expects Caltech101 under `data/caltech101/101_ObjectCategories`. If the dataset is not available locally yet, place a Caltech101 archive in the project root and run:

```bash
python -m image_retrieval.data.prepare_data
```

### 3. Train the model

```bash
python -m image_retrieval.training.train \
  --model-name resnet18 \
  --epochs 8 \
  --batch-size 16 \
  --image-size 224
```

### 4. Build the FAISS index

```bash
python -m image_retrieval.retrieval.build_index \
  --checkpoint artifacts/checkpoints/best_model.pth \
  --metric cosine
```

### 5. Evaluate retrieval

```bash
python -m image_retrieval.retrieval.evaluate --k 5
```

### 6. Generate visualization assets

```bash
python -m image_retrieval.retrieval.visualize --method pca
python -m image_retrieval.retrieval.visualize --method tsne
```

### 7. Launch Streamlit

```bash
streamlit run app/Home.py
```

Streamlit pages:

- `Page 1: Upload Image`
- `Page 2: Retrieve Similar Images`

## Docker

Build the image:

```bash
docker build -t image-retrieval-app .
```

Run the app:

```bash
docker run --rm -p 8501:8501 image-retrieval-app
```

Open `http://localhost:8501`.

If you want container changes to use local artifacts, mount the `artifacts/` directory:

```bash
docker run --rm -p 8501:8501 -v "$(pwd)/artifacts:/workspace/artifacts" image-retrieval-app
```

Windows PowerShell variant:

```powershell
docker run --rm -p 8501:8501 -v ${PWD}/artifacts:/workspace/artifacts image-retrieval-app
```

## Key Generated Artifacts

- `artifacts/checkpoints/best_model.pth`
- `artifacts/retrieval/faiss.index`
- `artifacts/retrieval/metadata.json`
- `artifacts/retrieval/evaluation.json`
- `artifacts/retrieval/visualizations/pca_embedding_plot.png`
- `artifacts/retrieval/visualizations/tsne_embedding_plot.png`

