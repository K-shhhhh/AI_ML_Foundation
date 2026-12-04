# LSTM Sentiment Analysis: Report

## Setup

IMDB movie reviews, binary sentiment (positive/negative), 49,582 reviews after dropping duplicates. Full custom pipeline: lowercase, remove HTML/URLs/punctuation, remove stopwords, stem, build a 5000 word vocabulary from training data only, encode and pad to a fixed length of 250 tokens. Train/validation/test split applied properly: validation (15% of the training data) used for checkpointing, test set touched exactly once, at final evaluation.

Architecture: `nn.Embedding(vocab_size, 100) -> nn.LSTM(100, 128, num_layers=1, batch_first=True) -> Dropout(0.2) -> Linear(128, 1)`. Trained for 40 epochs, batch size 128, `BCEWithLogitsLoss`, Adam. Training is not seeded, so exact numbers vary between runs.

## Results

Best checkpoint: epoch 38 of 40.

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Training | 89.48% | 87.69% | 91.94% | 89.77% |
| **Testing** | **82.74%** | **81.08%** | **85.58%** | **83.27%** |

Plain RNN on the same loaders: best validation loss 0.6928 (epoch 16). LSTM: best validation loss 0.4265 (epoch 38).

## Findings

**1. The plain RNN could not learn this task, the LSTM could.** On the same 250 token sequences, the same loaders and the same embedding and classifier head, the plain `nn.RNN` stayed at the coin flip loss of 0.693 for all 40 epochs (best validation loss 0.6928, drifting to about 0.74 by epoch 40). The LSTM reached a best validation loss of 0.4265 at epoch 38. This is the vanishing gradient problem over a 250 step sequence, and the LSTM's gated cell state is what lets the gradient through. It is a single run per model, so it shows the effect on this data rather than a general ranking of the two layers.

**2. The LSTM was slow to start and the run was unstable.** Validation loss stayed in a noisy band around 0.61 to 0.73 for the first 30 epochs, spiked to about 1.08 at epoch 32, then fell to about 0.43 by epoch 38. Because the best epoch is 38 of 40 and validation loss was still falling, 40 epochs may be too few. An earlier run of the same notebook peaked at epoch 29 with 83.1% test accuracy, so run to run variation is real.

**3. There is a gap between training and test performance** (89.5% vs 82.7% accuracy, about 7 points). Some of this is expected, and the checkpoint is taken from the best validation epoch rather than the last one.

**4. 83% test accuracy on IMDB sentiment is a credible result for a from scratch pipeline.** No pretrained embeddings (GloVe, Word2Vec) or pretrained language model are used. Every word vector was learned from this dataset alone, starting from random initialization.

**5. The model is unreliable on short sentences.** On six fresh sentences, "It was not good." scored 0.93 positive and "Two hours of my life I will never get back. Terrible." scored 0.88 positive. Short inputs are padded with `<PAD>` at the end up to 250 tokens and the model reads only the final hidden state, so the signal likely fades across roughly 240 padding steps. This was not tested.

## Next steps

- Pad at the start of the sequence, or mask padded steps, and check whether short sentence predictions improve.
- Train for more epochs with a fixed random seed, since the best epoch was 38 of 40 and runs vary.
- Try pretrained embeddings (GloVe) as a follow up comparison: same architecture, embeddings frozen or fine tuned, to see how much of the gap is due to learning embeddings from scratch on a relatively small dataset.
- Try `num_layers=2` or a higher dropout to see whether the training and test gap narrows.
