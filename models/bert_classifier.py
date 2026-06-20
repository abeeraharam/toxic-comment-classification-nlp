# models/bert_classifier.py

from transformers import TFBertForSequenceClassification
import tensorflow as tf
import config

def build_bert_classifier():
    """
    Loads and compiles a pre-trained BERT model for sequence classification.
    
    Returns:
        transformers.TFBertForSequenceClassification: A compiled model.
    """
    print(f"Loading pre-trained BERT model: {config.BERT_MODEL_NAME}")
    # model = TFBertForSequenceClassification.from_pretrained(config.BERT_MODEL_NAME)
    model = TFBertForSequenceClassification.from_pretrained(
        config.BERT_MODEL_NAME,
        num_labels=1,
        problem_type="single_label_classification"  # optional but recommended
    )

    
    # It's common to use a different optimizer like AdamW for Transformers
    optimizer = tf.keras.optimizers.Adam(learning_rate=3e-5)
    loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    metrics = [tf.keras.metrics.AUC(name='auc')]
    
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    
    print("BERT Model Summary:")
    model.summary()
    
    return model