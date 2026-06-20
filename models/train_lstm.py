# train_lstm.py

import tensorflow as tf
import config
from utils import data_loader, text_preprocessor, evaluation, tpu_manager
from models import lstm

def main():
    # 1. Get hardware strategy
    strategy = tpu_manager.get_strategy()

    # 2. Load and split data
    xtrain, xvalid, ytrain, yvalid = data_loader.get_train_val_split()

    # 3. Initialize and fit preprocessor
    preprocessor = text_preprocessor.TextPreprocessor()
    preprocessor.fit(list(xtrain) + list(xvalid))
    
    # 4. Create embedding matrix (the key additional step)
    embedding_matrix = preprocessor.create_embedding_matrix(
        config.GLOVE_EMBEDDING_PATH,
        preprocessor.word_index,
        config.EMBEDDING_DIM
    )

    # 5. Transform data
    xtrain_pad = preprocessor.transform(xtrain)
    xvalid_pad = preprocessor.transform(xvalid)

    # 6. Build and train model
    with strategy.scope():
        model = lstm.build_lstm(embedding_matrix)
    
    print("\nStarting LSTM model training...")
    model.fit(
        xtrain_pad,
        ytrain,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE * strategy.num_replicas_in_sync
    )
    print("Training complete.")

    # 7. Evaluate model
    print("\nEvaluating LSTM model...")
    scores = model.predict(xvalid_pad)
    auc_score = evaluation.roc_auc(scores, yvalid)
    print(f"LSTM - AUC Score: {auc_score:.4f}")
    
    return auc_score

if __name__ == '__main__':
    main()