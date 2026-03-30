# Mentor Handoff Notes

This repository contains the final project code, the trained model weights, and the retrieval artifacts needed to run the image retrieval system locally.

## Included Artifacts

- `artifacts/checkpoints/best_model.pth`
- `artifacts/retrieval/faiss.index`
- `artifacts/retrieval/metadata.json`
- `artifacts/retrieval/embeddings.npy`
- `artifacts/retrieval/labels.npy`
- `artifacts/retrieval/ids.npy`
- `artifacts/retrieval/evaluation.json`
- `artifacts/retrieval/visualizations/pca_embedding_plot.png`
- `artifacts/retrieval/visualizations/tsne_embedding_plot.png`

## Dataset Note

The extracted Caltech101 dataset is not committed to the repository. To run the app end to end, prepare the dataset locally and place it under `data/caltech101/`, or provide the Caltech101 archive and run:

```bash
python -m image_retrieval.data.prepare_data
```

## Launch

```bash
streamlit run app/Home.py
```

## Rebuild Index

```bash
python -m image_retrieval.retrieval.build_index --checkpoint artifacts/checkpoints/best_model.pth
```
