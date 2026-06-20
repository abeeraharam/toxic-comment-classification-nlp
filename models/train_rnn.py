# train_rnn.py

import tensorflow as tf
import config
from utils import data_loader, text_preprocessor, evaluation, tpu_manager
from models import simple_rnn

def main():
    # 1. Get hardware strategy
    strategy = tpu_manager.get_strategy()

    # 2. Load and split data
    xtrain, xvalid, ytrain, yvalid = data_loader.get_train_val_split()

    # 3. Initialize and fit preprocessor
    preprocessor = text_preprocessor.TextPreprocessor()
    preprocessor.fit(list(xtrain) + list(xvalid))
    
    # 4. Transform data
    xtrain_pad = preprocessor.transform(xtrain)
    xvalid_pad = preprocessor.transform(xvalid)

    # 5. Build and train model within strategy scope
    with strategy.scope():
        model = simple_rnn.build_simple_rnn(preprocessor.word_index)
    
    print("\nStarting SimpleRNN model training...")
    model.fit(
        xtrain_pad,
        ytrain,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE * strategy.num_replicas_in_sync
    )
    print("Training complete.")

    # 6. Evaluate model
    print("\nEvaluating SimpleRNN model...")
    scores = model.predict(xvalid_pad)
    auc_score = evaluation.roc_auc(scores, yvalid)
    print(f"SimpleRNN - AUC Score: {auc_score:.4f}")
    
    return auc_score

if __name__ == '__main__':
    main()