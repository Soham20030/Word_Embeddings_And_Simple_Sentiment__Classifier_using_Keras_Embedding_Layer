# Word Embeddings and Sentiment Classifier using Keras Embedding Layer

A comprehensive tutorial project demonstrating how to build a sentiment classification model using TensorFlow/Keras with custom word embeddings. This notebook provides a step-by-step guide to understanding word embeddings and their application in natural language processing tasks.

## 📋 Overview

This project implements a binary sentiment classifier that distinguishes between positive and negative movie reviews. It demonstrates the complete machine learning pipeline from text preprocessing to model training, evaluation, and embedding extraction.

## ✨ Features

- **Text Preprocessing**: Tokenization, sequence conversion, and padding using Keras Tokenizer
- **Custom Word Embeddings**: Learn word representations directly from the training data
- **Neural Network Architecture**: Simple yet effective model using Embedding, GlobalAveragePooling1D, and Dense layers
- **Embedding Visualization**: Extract and examine learned word embeddings
- **Sentiment Prediction**: Classify new sentences as positive or negative
- **Training Visualization**: Plot training/validation loss and accuracy over epochs

## 🛠️ Technologies

- **TensorFlow 2.x** / **Keras** - Deep learning framework
- **NumPy** - Numerical computations
- **Pandas** - Data manipulation
- **Matplotlib** - Visualization
- **scikit-learn** - Train/test splitting

## 📊 Dataset

The project uses a small demonstration dataset of 16 movie review sentences:
- 8 positive reviews (e.g., "I love this movie", "The acting was brilliant")
- 8 negative reviews (e.g., "I hate this movie", "The acting was awful")

**Note**: This is a minimal dataset for educational purposes. For production use, larger datasets (e.g., IMDB reviews, Amazon reviews) would be required.

## 🏗️ Model Architecture

```
Input (Padded Sequences)
    ↓
Embedding Layer (vocab_size=1000, embedding_dim=16)
    ↓
GlobalAveragePooling1D
    ↓
Dense(16, activation='relu')
    ↓
Dense(1, activation='sigmoid')  # Binary classification output
```

### Hyperparameters

- **Vocabulary Size**: 1000 words
- **Embedding Dimension**: 16
- **Max Sequence Length**: 10 tokens
- **Padding**: Post-padding
- **Truncation**: Post-truncation
- **Optimizer**: Adam
- **Loss Function**: Binary crossentropy
- **Epochs**: 30
- **Batch Size**: 4

## 🚀 Getting Started

### Prerequisites

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn
```

### Running the Notebook

1. Open `Word_Embeddings_And_Simple_Sentiment__Classifier_using_Keras_Embedding_Layer.ipynb` in Jupyter Notebook or Google Colab
2. Run all cells sequentially
3. The notebook includes:
   - Data preparation and preprocessing
   - Model building and compilation
   - Training with validation
   - Performance evaluation
   - Word embedding extraction
   - Prediction on new sentences

## 📚 Key Concepts Explained

### Word Embeddings
Word embeddings are dense vector representations of words that capture semantic relationships. Words with similar meanings have similar vector representations.

### Tokenization
Converts text into sequences of integers (tokens) that the model can process.

### Sequence Padding
Ensures all sequences have the same length by adding zeros (padding) or truncating longer sequences.

### GlobalAveragePooling1D
Averages the embedding vectors across the sequence length, creating a fixed-size representation regardless of input length.

## 📈 Results

The model demonstrates the learning process, though with such a small dataset, performance is limited. The notebook shows:
- Training progress over 30 epochs
- Loss and accuracy curves
- Learned word embeddings for key sentiment words (love, hate, great, terrible, happy, sad)
- Predictions on test sentences

## 🎓 Learning Outcomes

After completing this tutorial, you will understand:

- How to preprocess text data for neural networks
- How Keras Embedding layers work
- How to build a simple NLP classification model
- How to extract and examine learned word embeddings
- How to make predictions on new text data

## 📝 Example Usage

```python
# Predict sentiment of a new sentence
sentence = "I really love this film"
prediction = predict_sentence_sentiment(sentence)
# Output: Positive (probability = 0.5079)
```

## 🔍 Word Embeddings Example

The model learns embeddings that capture semantic meaning:
- **Positive words** (love, great, happy) have similar vector patterns
- **Negative words** (hate, terrible, sad) cluster together
- The embeddings are learned during training to optimize the classification task

## 📖 Additional Resources

- [TensorFlow Keras Documentation](https://www.tensorflow.org/api_docs/python/tf/keras)
- [Word Embeddings Guide](https://www.tensorflow.org/text/guide/word_embeddings)
- [Text Classification Tutorial](https://www.tensorflow.org/tutorials/text/text_classification_rnn)

## 🤝 Contributing

This is an educational project. Feel free to:
- Experiment with different architectures
- Try larger datasets
- Modify hyperparameters
- Add additional features

## 📄 License

This project is open source and available for educational purposes.

---

**Note**: This is a tutorial project designed for learning. For production sentiment analysis, consider using pre-trained models (e.g., BERT, GPT) or larger, more diverse datasets.

