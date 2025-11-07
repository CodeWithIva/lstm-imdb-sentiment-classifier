# -------------------------------------------------------------
# PROJECT 3: MOVIE REVIEW SENTIMENT CLASSIFIER (LSTM)
# -------------------------------------------------------------
# This script builds and trains a Recurrent Neural Network (RNN) 
# using the LSTM architecture to perform Sentiment Analysis on 
# 50,000 IMDb movie reviews, classifying them as Positive or Negative.

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.datasets import imdb
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

# --- CONFIGURATION AND HYPERPARAMETERS ---
# Max number of words to consider in the vocabulary (the 'word list' size)
MAX_WORDS = 10000  # <-- REVERTED to original 10,000 (removes noise)
# Max length of any review (longer reviews will be cut, shorter ones padded)
MAX_LEN = 256
# The size of the vector space where words are mapped (for the Embedding Layer)
EMBEDDING_DIM = 128
# Number of training epochs
EPOCHS = 10
# Filepath for saving the training visualization
IMAGE_FILEPATH = 'sentiment_training_curves.png'


# -------------------------------------------------------------
# STEP 1: Load and Preprocess Text Data
# -------------------------------------------------------------

def load_and_prepare_text_data():
    """Loads IMDb data and prepares it for the LSTM network."""

    print("--- STEP 1: Loading and Preparing Text Data ---")

    # Load the IMDb dataset. It's already tokenized (words -> numbers)
    (X_train_raw, y_train), (X_test_raw, y_test) = imdb.load_data(num_words=MAX_WORDS)

    print(f"Original Training Set Size: {len(X_train_raw)} reviews")

    # Pad sequences to ensure all reviews have the exact same length (MAX_LEN)
    # This is critical for the model to process reviews as consistent inputs.
    X_train_padded = pad_sequences(X_train_raw, maxlen=MAX_LEN)
    X_test_padded = pad_sequences(X_test_raw, maxlen=MAX_LEN)

    print(f"Padded Review Shape (LSTM-Ready): {X_train_padded.shape}")
    print("Text data loading and padding complete.")

    return X_train_padded, X_test_padded, y_train, y_test


# -------------------------------------------------------------
# STEP 2: Build the LSTM Architecture
# -------------------------------------------------------------

def build_lstm_model():
    """Defines the LSTM architecture for sentiment classification."""

    print("\n--- STEP 2: Building LSTM Architecture ---")

    model = Sequential([
        # 1. EMBEDDING LAYER: The 'Linguist'
        # Maps each word (token index) into a dense, fixed-size vector (EMBEDDING_DIM).
        # This converts sparse, high-dimensional word data into meaningful, continuous vectors.
        Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),

        # 2. LSTM LAYER: The 'Memory'
        # Units are 256 (retained the memory boost) for greater context retention.
        LSTM(units=256, name='LSTM_Memory'),

        # 3. DENSE HIDDEN LAYER: The 'Processor'
        # Processes the final output vector from the LSTM layer.
        Dense(units=64, activation='relu', name='Dense_Hidden'),

        # 4. DROPOUT: The 'Regularizer'
        # Randomly ignores 50% of neurons during training to prevent overfitting.
        Dropout(0.5),

        # 5. DENSE OUTPUT LAYER
        # Outputs a single probability between 0 and 1 (Sigmoid), where 1 is Positive Sentiment.
        Dense(units=1, activation='sigmoid', name='Output')
    ])

    # Compile the model
    # Binary crossentropy is used because this is a binary classification (Positive/Negative)
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    model.summary()
    return model


# -------------------------------------------------------------
# STEP 3: Train and Evaluate the Model
# -------------------------------------------------------------

def train_and_evaluate(model, X_train, X_test, y_train, y_test):
    """Trains the LSTM and evaluates its performance."""

    print(f"\n--- STEP 3: Training the Model ({EPOCHS} Epochs) ---")

    history = model.fit(X_train, y_train,
                        epochs=EPOCHS,
                        batch_size=128,  # Larger batch size for large dataset
                        validation_data=(X_test, y_test),
                        verbose=1)

    # Evaluate the final performance on the test set
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n--- Evaluation Results ---")
    print(f"Final Test Accuracy: {accuracy * 100:.2f}%")

    # Make predictions for the classification report
    y_pred_probs = model.predict(X_test)
    # Convert probabilities to binary classes (0 or 1)
    y_pred = np.where(y_pred_probs > 0.5, 1, 0)

    # Print a detailed classification report
    print("\n--- Detailed Classification Report ---")
    # Target names 0: Negative, 1: Positive
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

    return history


# -------------------------------------------------------------
# STEP 4: Visualization of Training Curves
# -------------------------------------------------------------

def plot_training_history(history):
    """Plots the model's accuracy and loss over the epochs."""

    print("\n--- STEP 4: Generating Visualization Plot ---")

    plt.figure(figsize=(12, 5))

    # Subplot 1: Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('LSTM Model Accuracy Over Epochs')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)

    # Subplot 2: Loss (Error)
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('LSTM Model Loss Over Epochs')
    plt.ylabel('Loss (Error)')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)

    plt.suptitle("IMDb Sentiment Analysis LSTM Training History", fontsize=16)
    plt.savefig(IMAGE_FILEPATH)
    plt.show()


# -------------------------------------------------------------
# MAIN EXECUTION BLOCK
# -------------------------------------------------------------

if __name__ == "__main__":
    # Load and prepare data
    X_train, X_test, y_train, y_test = load_and_prepare_text_data()

    # Build the model
    model = build_lstm_model()

    # Train and evaluate
    history = train_and_evaluate(model, X_train, X_test, y_train, y_test)

    # Visualization
    plot_training_history(history)

    print("\nProject 3 Complete: LSTM Model Trained and Evaluated.")