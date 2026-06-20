# utils/bert_preprocessor.py

from transformers import BertTokenizerFast
import numpy as np
import config

def get_bert_tokenizer():
    """
    Initializes and returns a pre-trained BERT tokenizer.
    """
    return BertTokenizerFast.from_pretrained(config.BERT_MODEL_NAME)

def encode_texts(tokenizer, texts):
    """
    Encodes texts for BERT input.
    
    Args:
        tokenizer: A Hugging Face tokenizer instance.
        texts (list): A list of text strings.
        
    Returns:
        dict: A dictionary containing 'input_ids' and 'attention_mask'.
    """
    print("Encoding texts for BERT...")
    encodings = tokenizer(
        texts,
        truncation=True,
        padding='max_length',
        max_length=config.BERT_MAX_LEN,
        return_tensors='np'  # Return numpy arrays
    )
    return {'input_ids': encodings['input_ids'], 'attention_mask': encodings['attention_mask']}