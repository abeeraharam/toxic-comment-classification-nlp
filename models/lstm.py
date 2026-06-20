# models/lstm.py
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
import config

def build_lstm(embedding_matrix):
    """
    Builds an LSTM model with pre-trained GloVe embeddings.
    
    Args:
        embedding_matrix (numpy.ndarray): The pre-trained GloVe embedding matrix.
        
    Returns:
        tensorflow.keras.Model: A compiled Keras model.
    """
    model = Sequential()
    model.add(Embedding(
        input_dim=embedding_matrix.shape[0],
        output_dim=embedding_matrix.shape[1],
        weights=[embedding_matrix],
        input_length=config.MAX_LEN,
        trainable=False  # Freeze the embedding layer
    ))
    model.add(LSTM(config.RNN_UNITS))
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    
    print("LSTM Model Summary:")
    model.summary()
    
    return model