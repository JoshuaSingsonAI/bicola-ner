# 🏷️ BicolaNER: Named Entity Recognition in Central Bikol Language

**BicolaNER** is an academic research and development project focused on building Named Entity Recognition (NER) models and datasets for **Central Bikol**, a low-resource Austronesian language spoken primarily in the Bicol Region of the Philippines. 

This repository contains the annotated dataset, guidelines, and spaCy/calamanCy pipeline configurations used to train and evaluate transfer-learning NER models for low-resource Philippine languages.

---

## 📊 Dataset Statistics

The dataset consists of Central Bikol news articles, literature, and local narratives manually annotated by language experts. It supports standard entity tags:

*   **`PER` (Person):** Individual names, historical figures, and fictional characters.
*   **`ORG` (Organization):** Government entities, local corporations, academic institutions, and groups.
*   **`LOC` (Location):** Regions, cities, barangays, bodies of water, and geographic coordinates.

### Dataset Splits
The data is distributed in structured JSONL format (compatible with spaCy/Prodigy):
*   `nerCombined.jsonl` (Complete aggregated dataset)
*   `datasets/annotated/ner1_74.jsonl`
*   `datasets/annotated/ner75_148.jsonl`
*   `datasets/annotated/ner149_222.jsonl`
*   `datasets/annotated/ner297_370.jsonl`

---

## 🛠️ Model Architecture & Transfer Learning

Due to the scarcity of native Central Bikol pre-trained models, this project utilizes **transfer learning** and pipeline adaptation using:
1.  **spaCy (v3.x):** For core tokenization, parsing, and pipeline orchestration.
2.  **calamanCy:** A pre-trained NLP pipeline for Tagalog (another major Philippine language). By leveraging Tagalog's shared syntactic characteristics and lexical similarities, we achieve significantly higher baseline metrics compared to training from scratch.

### Pipeline Pipeline
```
[Raw Central Bikol Text] 
          ↓
[Custom Tokenizer (Central Bikol Rules)]
          ↓
[calamanCy Tagalog Vector Base / Transformer Embeddings]
          ↓
[spaCy Entity Recognizer (NER Component)]
          ↓
[Annotated Entity Spans (LOC, PER, ORG)]
```

---

## 🚀 Getting Started

### 1. Installation
Clone the repository and install the dependencies:
```bash
pip install spacy spacy-transformers pandas scikit-learn
# Install calamanCy pre-trained Tagalog model (e.g. tl_calamancy_md-0.1.0)
pip install https://github.com/ljvmiranda921/calamanCy/releases/download/v0.1.0/tl_calamancy_md-0.1.0.tar.gz
```

### 2. Running the Model and Notebooks
Open the Jupyter notebook `calamanCy.ipynb` to walk through:
*   Loading and parsing the JSONL datasets.
*   Formatting data into spaCy Binary format (`.spacy`).
*   Configuring the training pipeline (`config.cfg`).
*   Executing the training loop and generating evaluation reports.

```bash
jupyter notebook calamanCy.ipynb
```

---

## 📈 Performance & Results
Model evaluations are computed using precision, recall, and F1-score across all three entity categories. Detailed baseline evaluation metrics, training curves, and analysis reports are located in the [Guide/](file:///D:/GitHub%20Projects/bicola-ner/Guide) folder.

---

## 📚 Citation and Licensing
This project was developed as part of a BS Computer Science Thesis. 
If you use the BicolaNER dataset or model configuration in your research, please cite:
```bibtex
@thesis{singson2026bicolaner,
  title={Named Entity Recognition in Central Bikol Language using Transfer Learning Pipelines},
  author={Singson, Joshua Jade A.},
  year={2026},
  school={BSCS}
}
```
*Licensed under the [MIT License](LICENSE).*
