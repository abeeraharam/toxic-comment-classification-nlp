# utils/text_preprocessor.py

import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tqdm import tqdm
import config

class TextPreprocessor:
    """
    A class to handle text tokenization, sequence conversion, and padding
    for RNN-based models.
    """
    def __init__(self, max_len=config.MAX_LEN, num_words=None):
        self.tokenizer = Tokenizer(num_words=num_words)
        self.max_len = max_len
        self.word_index = None

    def fit(self, texts):
        """
        Fits the tokenizer on a list of texts.
        
        Args:
            texts (list): A list of text strings.
        """
        print("Fitting tokenizer...")
        self.tokenizer.fit_on_texts(texts)
        self.word_index = self.tokenizer.word_index
        print(f"Tokenizer fitted on {len(self.word_index)} unique words.")

    def transform(self, texts):
        """
        Transforms texts to padded sequences.
        
        Args:
            texts (list): A list of text strings.
            
        Returns:
            numpy.ndarray: Padded sequences.
        """
        print("Transforming text to padded sequences...")
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded_sequences = pad_sequences(sequences, maxlen=self.max_len)
        return padded_sequences

    @staticmethod
    def create_embedding_matrix(glove_path, word_index, embedding_dim):
        """
        Creates an embedding matrix from pre-trained GloVe embeddings.
        
        Args:
            glove_path (str): Path to the GloVe file.
            word_index (dict): A dictionary mapping words to integers.
            embedding_dim (int): The dimension of the embeddings.
            
        Returns:
            numpy.ndarray: The embedding matrix.
        """
        print(f"Loading GloVe embeddings from {glove_path}...")
        embeddings_index = {}
        with open(glove_path, encoding='utf8') as f:
            for line in f:
                values = line.split()
                word = ''.join(values[:-embedding_dim])
                coefs = np.asarray(values[-embedding_dim:], dtype='float32')
                embeddings_index[word] = coefs
        print(f"Found {len(embeddings_index)} word vectors in GloVe file.")

        print("Creating embedding matrix...")
        embedding_matrix = np.zeros((len(word_index) + 1, embedding_dim))
        for word, i in tqdm(word_index.items()):
            embedding_vector = embeddings_index.get(word)
            if embedding_vector is not None:
                embedding_matrix[i] = embedding_vector
        
        print("Embedding matrix created.")
        return embedding_matrix