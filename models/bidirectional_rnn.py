# models/bidirectional_rnn.py

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Bidirectional
import config

def build_bidirectional_rnn(embedding_matrix):
    """
    Builds a Bidirectional LSTM model with pre-trained GloVe embeddings.
    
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
        trainable=False
    ))
    model.add(Bidirectional(LSTM(config.RNN_UNITS)))
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    
    print("Bidirectional RNN Model Summary:")
    model.summary()
    
    return model