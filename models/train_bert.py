# train_bert.py

import tensorflow as tf
import config
from utils import data_loader, evaluation, tpu_manager
from models import bert_classifier, bert_preprocessor

def main():
    strategy = tpu_manager.get_strategy()
    
    # 1. Load data (using the same loader)
    xtrain, xvalid, ytrain, yvalid = data_loader.get_train_val_split()

    # 2. Use the BERT-specific preprocessor
    tokenizer = bert_preprocessor.get_bert_tokenizer()
    xtrain_encoded = bert_preprocessor.encode_texts(tokenizer, xtrain.tolist())
    xvalid_encoded = bert_preprocessor.encode_texts(tokenizer, xvalid.tolist())

    # 3. Build and fine-tune model
    with strategy.scope():
        model = bert_classifier.build_bert_classifier()
        
    print("\nStarting BERT model fine-tuning...")
    model.fit(
        xtrain_encoded,
        ytrain,
        validation_data=(xvalid_encoded, yvalid),
        epochs=5,  # Fine-tuning often requires fewer epochs
        batch_size=12 * strategy.num_replicas_in_sync # BERT models often require smaller batch sizes
    )
    print("Fine-tuning complete.")

    # 4. Evaluate model
    print("\nEvaluating BERT model...")
    # The output of the model is logits, we need to apply a softmax/sigmoid
    predictions = model.predict(xvalid_encoded)['logits']
    # scores = tf.nn.softmax(predictions, axis=1)[:, 1].numpy() # Get probability of the positive class
    scores = tf.nn.sigmoid(predictions).numpy().flatten()
    
    auc_score = evaluation.roc_auc(scores, yvalid)
    print(f"BERT - AUC Score: {auc_score:.4f}")
    
    return auc_score

if __name__ == '__main__':
    main()