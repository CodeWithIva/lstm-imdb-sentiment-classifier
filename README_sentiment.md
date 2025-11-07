# **🎥 Project 3: IMDb Movie Review Sentiment Classifier (LSTM)**

This project utilizes a Recurrent Neural Network (RNN) with Long Short-Term Memory (LSTM) cells to classify 50,000 movie reviews as either **Positive** or **Negative**. This demonstrates mastery of Natural Language Processing (NLP) foundations.

## **Results Summary**

| Metric | Description | Value |
| :---- | :---- | :---- |
| **Model Architecture** | Recurrent Neural Network (RNN) with LSTM cells | Ideal for sequence data, allowing the model to "remember" context over long distances in the text. |
| **Final Test Accuracy** | Awaiting optimized result (Target: \> 85.48%) | The best accuracy achieved after blending the clean 10k vocabulary with the powerful 256-unit memory. |
| **Key Optimization** | **Vocabulary Size (MAX\_WORDS)** | Reverting from 20,000 to 10,000 words. This eliminated rare words and noise, significantly improving the signal-to-noise ratio for better learning. |

## **Optimization Insight: The Signal vs. Noise Trade-off**

Through iterative tuning, we identified that simply increasing the vocabulary size introduces unnecessary complexity and causes the model to struggle with generalization.

* In the **20,000-word run**, the model was confused by noisy words, causing the Validation Accuracy to drop early (a sign of **overfitting**).  
* By focusing on the **most reliable 10,000 words** and maintaining the high-capacity **256 LSTM units**, we expect the Validation Accuracy curve to stay tight with the training curve and rise higher, achieving our target accuracy.

## **Technical Deep Dive (The Layers)**

| Layer/Step | Purpose (The "Why") | Key Setting |
| :---- | :---- | :---- |
| **Tokenization** | Converts every unique word into a numerical ID. | MAX\_WORDS \= 10000 |
| **Embedding** | Converts the numerical ID into a **128-dimensional vector** that captures the word's meaning (semantic similarity). | EMBEDDING\_DIM \= 128 |
| **LSTM (Core)** | The "memory cell" that processes words sequentially, retaining or forgetting context over the 256-token sequence length. | units \= 256 |
| **Dropout** | Randomly ignores neurons to force the model to learn multiple, robust paths to the answer, preventing overfitting. | 0.5 |
| **Output Layer** | Outputs the final probability (0 to 1\) for positive sentiment. | activation='sigmoid' |

## **🛠 How to Run This Project**

### **1\. Requirements**

Install the necessary dependencies using pip:

pip install tensorflow numpy matplotlib scikit-learn

### **2\. Execution**

Run the main Python script from your terminal:

python sentiment\_classifier\_lstm.py  
