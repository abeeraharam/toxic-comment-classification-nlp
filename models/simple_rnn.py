# models/simple_rnn.py

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
import config

def build_simple_rnn(word_index):
    """
    Builds a SimpleRNN model without pre-trained embeddings.
    
    Args:
        word_index (dict): The word index from the tokenizer.
        
    Returns:
        tensorflow.keras.Model: A compiled Keras model.
    """
    model = Sequential()
    model.add(Embedding(
        input_dim=len(word_index) + 1,
        output_dim=config.EMBEDDING_DIM,
        input_length=config.MAX_LEN
    ))
    model.add(SimpleRNN(config.RNN_UNITS))
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    
    print("SimpleRNN Model Summary:")
    model.summary()
    
    return model