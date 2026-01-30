# CLAUDE.md - AI Assistant Guide for RemoteSensingImageCaptioningGNNs

## Project Overview

**Project Name:** Provone
**Purpose:** A Graph Neural Network-based system for generating natural language captions from remote sensing (satellite/aerial) images. The project uses scene graphs extracted from images to generate descriptive captions through various GNN architectures.

**Core Pipeline:**
```
Remote Sensing Image → Triplet Extraction → Scene Graph Construction → GNN Encoding → Caption Decoding → Natural Language Caption
```

## Technology Stack

- **Deep Learning:** PyTorch
- **Graph Processing:** DGL (Deep Graph Library)
- **Text Embeddings:** Hugging Face Transformers (BERT)
- **Image Processing:** OpenCV (cv2), PIL, torchvision
- **Pre-trained Vision Models:** ResNet-152, VGG-16
- **Evaluation Metrics:** pycocoevalcap (BLEU, CIDEr, ROUGE, SPICE)

## Directory Structure

```
RemoteSensingImageCaptioningGNNs/
├── run.py                    # Main entry point - CLI interface
├── maingnn.py               # Training/testing dispatcher
├── models.py                # Neural network model definitions
├── gnn.py                   # GNN architectures (GAT, GCN, MLAP)
├── dataset.py               # Dataset classes and collate functions
├── train.py                 # Trainer classes for different tasks
├── eval.py                  # Evaluation functions
├── graph_utils.py           # Graph construction and utility functions
├── extract_triplets.py      # Triplet extraction from captions
├── create_graph_data.py     # Graph data preprocessing
├── clusterize.py            # K-means clustering for triplets
├── produce_graph_libs.py    # Graph library production
├── pycocoevalcap/           # Evaluation metrics (BLEU, CIDEr, etc.)
│   ├── bleu/
│   ├── cider/
│   ├── rouge/
│   ├── spice/
│   └── tokenizer/
├── example_dataset/         # Sample data for testing
└── dataset/                 # Full datasets (gitignored)
    ├── UCM_dataset/
    └── RSICD_dataset/
```

## Key Modules

### Entry Point (`run.py`)
CLI interface that dispatches to `train_gnn()` or `test_gnn()` based on arguments.

### Models (`models.py`)

| Class | Purpose |
|-------|---------|
| `TripletClassifier` | ResNet-152 based image → triplet classifier |
| `CaptionGenerator` | GNN encoder + decoder for triplet → caption |
| `AugmentedCaptionGenerator` | Caption generation with image+graph fusion |
| `FinalModel` | Full pipeline: image → triplets → captions |
| `MultiHeadClassifier` | Multi-head triplet classification |
| `TextGenerator` | Sequential caption generation (GRU/LSTM based) |

### GNN Architectures (`gnn.py`)

| Class | Purpose |
|-------|---------|
| `GATLayer` | Graph Attention Network layer with multi-head attention |
| `GNN` | Wrapper supporting GAT and GCN with global attention pooling |
| `MLAPModel` | Multi-Layer Aggregation Parser with virtual nodes |
| `LSTMDecoder` | LSTM-based caption decoder |
| `decoderRNN` | RNN-based caption decoder |

### Datasets (`dataset.py`)

| Class | Purpose |
|-------|---------|
| `TripletDataset` | Base class for triplet-based datasets |
| `UCMDataset` | UCM (UC Merced Land Use) dataset handler |
| `RSICDDataset` | RSICD (Remote Sensing Image Captioning Dataset) handler |

**Collate Functions:**
- `collate_fn_classifier` - For triplet classification
- `collate_fn_captions` - For caption generation
- `collate_fn_full` - For full pipeline
- `collate_fn_waterfall` - For waterfall architecture

### Trainers (`train.py`)

| Class | Purpose |
|-------|---------|
| `classifier_trainer` | Trains triplet classifiers |
| `caption_trainer` | Trains caption generators |
| `augmented_caption_trainer` | Trains augmented caption models |
| `full_pipeline_trainer` | Trains complete image→caption pipeline |
| `waterfall_trainer` | Trains waterfall pipeline |

## Supported Tasks

| Task | Description | Entry |
|------|-------------|-------|
| `tripl2caption` | Generate captions from ground-truth triplets | `maingnn.py:33` |
| `img2tripl` | Classify triplets from images | `maingnn.py:71` |
| `img2caption` | End-to-end image to caption | `maingnn.py:145` |
| `augmented_tripl2caption` | Caption generation with image features | `maingnn.py:105` |
| `waterfall` | Two-stage waterfall pipeline | `maingnn.py:214` |
| `finetune` | Fine-tune pre-trained models | `maingnn.py:189` |

## Command Line Interface

```bash
python run.py --task <task> [options]
```

### Required Arguments
- `--task`: Task to run (tripl2caption, img2tripl, img2caption, augmented_tripl2caption, waterfall)

### Common Arguments
| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | `ucm` | Dataset: `ucm` or `rsicd` |
| `--e` | `10` | Number of epochs |
| `--lr` | `0.0001` | Learning rate |
| `--bs` | `8` | Batch size |
| `--decoder` | `linear` | Decoder type: `linear`, `lstm`, `rnn` |
| `--name` | `GNN.pth` | Model save filename |
| `--gnn` | `gat` | GNN type: `gat`, `gcn`, `mlap` |
| `--depth` | `1` | GNN depth |
| `--es` | `False` | Enable early stopping |
| `--thresh` | `1` | Early stopping threshold |
| `--test` | `False` | Run in test mode |
| `--o` | `captions.json` | Output file for results |
| `--vir` | `False` | Use virtual node (MLAP) |
| `--attr` | `False` | Use node attributes |
| `--plt` | `False` | Save training plots |
| `--combo` | `False` | Use combined loss |
| `--pil` | `False` | Use PIL for images (vs OpenCV) |

### Example Commands

```bash
# Train caption generation from triplets
python run.py --task tripl2caption --dataset ucm --e 50 --lr 0.0001 --bs 8 --decoder lstm --name caption_model.pth

# Train full pipeline with early stopping
python run.py --task img2caption --dataset ucm --e 100 --decoder rnn --gnn mlap --es --thresh 5 --plt

# Test a trained model
python run.py --task tripl2caption --test --name caption_model.pth --o results.json

# Train with MLAP and virtual nodes
python run.py --task tripl2caption --gnn mlap --vir --depth 3
```

## Dataset Structure

### UCM Dataset
```
dataset/UCM_dataset/
├── images/                          # Image files
├── filenames/
│   ├── filenames_train.txt
│   ├── filenames_val.txt
│   ├── filenames_test.txt
│   └── descriptions_UCM.txt         # Caption annotations
├── triplets_ucm.json                # Extracted triplets
├── caption_dict_UCM.json            # Word-to-index vocabulary
└── Graph_data/                      # Pre-computed graph data
```

### RSICD Dataset
```
dataset/RSICD_dataset/
├── RSICD_images/                    # Image files
├── polished_dataset.json            # Annotations
├── triplets_rsicd.json              # Extracted triplets
├── caption_dict_RSICD.json          # Word-to-index vocabulary
└── Graph_data/                      # Pre-computed graph data
```

## Data Preprocessing

### 1. Extract Triplets
```bash
python extract_triplets.py
```
Extracts (subject, relation, object) triplets from captions using scene graph parser.

### 2. Create Graph Data
```bash
python create_graph_data.py
```
Converts triplets to DGL graph format with BERT embeddings for node features.

### 3. Clustering (Optional)
```bash
python clusterize.py
```
Performs K-means clustering on triplet features for dimensionality reduction.

## Code Conventions

### Model Definition Pattern
```python
class MyModel(nn.Module):
    def __init__(self, ...):
        super(MyModel, self).__init__()
        # Initialize layers

    def forward(self, ...):
        # Forward pass
        return output

    def _loss(self, out, labels, ...):
        # Loss computation
        return loss

    def sample(self, ...):
        # Inference/sampling mode
        self.eval()
        with torch.no_grad():
            ...
```

### Trainer Pattern
```python
class my_trainer():
    def __init__(self, model, dataset_train, dataset_val, collate_fn, ...):
        self.model = model
        self.device = torch.device("cuda:0")
        ...

    def fit(self, epochs, learning_rate, batch_size, criterion, early_stopping=False, ...):
        trainloader = DataLoader(...)
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate)

        for epoch in range(epochs):
            self.model.train()
            for data in tqdm(trainloader):
                # Training loop
                ...

            with torch.no_grad():
                self.model.eval()
                # Validation loop
                ...

        torch.save(self.model, self.save_path)
```

### Dataset Pattern
```python
class MyDataset(TripletDataset):
    def __init__(self, ..., return_keys, split='train'):
        super().__init__(graph_path, word2idx_path, return_keys, split)
        # Load images, triplets, captions

    def __getitem__(self, index):
        sample = {...}
        out = {key: sample[key] for key in self.return_keys}
        return out
```

## Important Patterns

### Device Handling
```python
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = model.to(device)
data = data.to(device)
```

### Graph Batching with DGL
```python
import dgl
graphs = dgl.batch([dgl.graph((src_id, dst_id)) for src_id, dst_id in zip(src_ids, dst_ids)])
graphs = graphs.to(device)
```

### BERT Feature Extraction
```python
from transformers import BertModel, BertTokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")
# Use for node feature generation
```

### Early Stopping
```python
if early_stopping:
    if (val_loss < val_max) and (train_loss < train_max):
        val_max, train_max = val_loss, train_loss
        best_model = self.model
    else:
        tollerance += 1
        if tollerance > tol_threshold:
            break
        self.model = best_model  # Restore best
```

## Evaluation Metrics

The project uses pycocoevalcap for evaluation:
- **BLEU**: N-gram precision based metric
- **CIDEr**: Consensus-based image description evaluation
- **ROUGE**: Recall-oriented metric
- **SPICE**: Semantic propositional image caption evaluation

## Common Issues and Solutions

### Memory Issues
- Reduce batch size (`--bs`)
- Use gradient accumulation
- For large datasets, precompute graph features

### Training Instability
- Use early stopping (`--es --thresh 5`)
- Try different decoders (`--decoder lstm` vs `rnn`)
- Adjust learning rate (`--lr`)

### PIL vs OpenCV
- Use `--pil` flag for PIL image loading
- OpenCV loads BGR, code converts to RGB: `img[:,:,::-1]`

## Files Ignored by Git
```
*.zip, *.pth, *.json, *.csv, *.pkl, *.png
pre_trained_models/, dataset/, Results/, weights/, yolov5/
```

## Recent Development Focus
Based on recent commits, active development areas include:
- Waterfall pipeline architecture
- RNN decoder improvements
- Multi-task learning refinements

## Adding New Features

### Adding a New GNN Type
1. Define the layer in `gnn.py`
2. Add condition in `GNN` or `MLAPModel` class
3. Update `CaptionGenerator` to use the new type

### Adding a New Task
1. Add task logic in `train_gnn()` and `test_gnn()` in `maingnn.py`
2. Create trainer class in `train.py` if needed
3. Create evaluation function in `eval.py`
4. Update CLI in `run.py` if new arguments needed

### Adding a New Dataset
1. Create dataset class extending `TripletDataset` in `dataset.py`
2. Add collate function if needed
3. Add dataset paths in `maingnn.py` for each task
