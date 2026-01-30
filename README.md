# Cyberbullying Detection using IndoBERTweet-BiLSTM

Indonesian cyberbullying detection system using IndoBERTweet pre-trained model combined with BiLSTM architecture.

## Overview

This research implements a hybrid deep learning approach for detecting cyberbullying in Indonesian social media text, specifically Twitter. The model combines:
- **IndoBERTweet** (pre-trained on Indonesian Twitter corpus)
- **Bidirectional LSTM** for sequential modeling
- **Global Max Pooling** for feature aggregation

## Performance

- **F1-Score**: 0.8753
- **Accuracy**: 85.95%
- **Precision**: 86.31%
- **Recall**: 88.80%
- **ROC-AUC**: 0.9291
- **PR-AUC**: 0.9425

## Dataset

The model is trained on Indonesian Hate Speech Dataset containing 13,091 tweets after preprocessing, with binary classification:
- **Cyberbullying** (55.54%)
- **Non-Cyberbullying** (44.46%)

## Key Features

- Dictionary-based selective normalization for Indonesian slang
- Class weighting (1.12 for minority, 0.90 for majority)
- Label smoothing (α=0.05) for regularization
- Fine-tuning of last 6 BERT layers
- Optimized threshold at 0.35 for content moderation use case

## Repository Structure

```
├── indobertweet+bilstm.ipynb         # Main training notebook
├── train_script.py                    # Training script
├── dataset/                           # Dataset files
│   ├── Hate Speech Dataset Binary Only.csv
│   └── New Kamusalay.csv             # Indonesian slang dictionary
└── doc/                               # Documentation
    ├── bab2.txt                       # Methodology
    ├── bab3.txt                       # Results & Discussion
    └── bab4.txt                       # Conclusion
```

## Requirements

```
tensorflow>=2.10.0
transformers>=4.20.0
pandas
numpy
scikit-learn
matplotlib
seaborn
```

## Usage

### Training

```python
# Run the main training notebook
jupyter notebook indobertweet+bilstm.ipynb

# Or use the training script
python train_script.py
```

### Model Architecture

- **Backbone**: IndoBERTweet (indolem/indobertweet-base-uncased)
- **BiLSTM Units**: 192 per direction (384 total)
- **Dense Layer**: 256 units
- **Dropout**: 0.15
- **Activation**: Sigmoid (binary classification)

### Preprocessing

- URL removal
- @mention normalization
- Emoticon removal
- Selective slang normalization (dictionary-based)
- Character repetition normalization
- Max sequence length: 128 tokens

## Baseline Comparison

| Model | Accuracy | F1-Score | Recall | ROC-AUC | PR-AUC |
|-------|----------|----------|--------|---------|--------|
| **IndoBERTweet-BiLSTM** | **0.8595** | **0.8753** | **0.8880** | **0.9291** | **0.9425** |
| IndoBERT-BiLSTM | 0.7934 | 0.8290 | 0.9010 | 0.8723 | 0.8820 |
| IndoBERT-P1-BiLSTM | 0.8381 | 0.8632 | 0.9196 | 0.9201 | 0.9317 |

## Citation

If you use this code in your research, please cite:

```
[Your paper citation will be added here]
```

## License

[Specify your license]

## Contact

For questions and feedback, please open an issue or contact [your contact info].

## Acknowledgments

- IndoBERTweet model by IndoLEM
- Original hate speech dataset by Ibrohim & Budi (2019)
