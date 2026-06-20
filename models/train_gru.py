# train_gru.py

import tensorflow as tf
import config
from utils import data_loader, text_preprocessor, evaluation, tpu_manager
from models import gru

def main():
    strategy = tpu_manager.get_strategy()
    xtrain, xvalid, ytrain, yvalid = data_loader.get_train_val_split()
    preprocessor = text_preprocessor.TextPreprocessor()
    preprocessor.fit(list(xtrain) + list(xvalid))
    embedding_matrix = preprocessor.create_embedding_matrix(
        config.GLOVE_EMBEDDING_PATH,
        preprocessor.word_index,
        config.EMBEDDING_DIM
    )
    xtrain_pad = preprocessor.transform(xtrain)
    xvalid_pad = preprocessor.transform(xvalid)

    with strategy.scope():
        model = gru.build_gru(embedding_matrix)
    
    print("\nStarting GRU model training...")
    model.fit(
        xtrain_pad,
        ytrain,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE * strategy.num_replicas_in_sync
    )
    print("Training complete.")

    print("\nEvaluating GRU model...")
    scores = model.predict(xvalid_pad)
    auc_score = evaluation.roc_auc(scores, yvalid)
    print(f"GRU - AUC Score: {auc_score:.4f}")
    
    return auc_score

if __name__ == '__main__':
    main()