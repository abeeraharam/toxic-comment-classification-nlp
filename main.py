# main.py

import argparse
import pandas as pd

# Dynamically import training scripts
# import models.train_rnn
# import models.train_lstm
# import models.train_gru
# import models.train_bidirectional
# import models.train_bert
from models import train_rnn, train_lstm, train_gru, train_bidirectional, train_bert


def run_all_models():
    """Runs all model training scripts and collects their scores."""
    scores = []
    
    print("\n" + "="*50)
    print("RUNNING: SimpleRNN")
    print("="*50)
    auc_rnn = train_rnn.main()
    scores.append({'Model': 'SimpleRNN', 'AUC_Score': auc_rnn})
    
    print("\n" + "="*50)
    print("RUNNING: LSTM with GloVe")
    print("="*50)
    auc_lstm = train_lstm.main()
    scores.append({'Model': 'LSTM', 'AUC_Score': auc_lstm})
    
    print("\n" + "="*50)
    print("RUNNING: GRU with GloVe")
    print("="*50)
    auc_gru = train_gru.main()
    scores.append({'Model': 'GRU', 'AUC_Score': auc_gru})

    print("\n" + "="*50)
    print("RUNNING: Bidirectional RNN with GloVe")
    print("="*50)
    auc_bidir = train_bidirectional.main()
    scores.append({'Model': 'Bidirectional-LSTM', 'AUC_Score': auc_bidir})

    print("\n" + "="*50)
    print("RUNNING: BERT")
    print("="*50)
    auc_bert = train_bert.main()
    scores.append({'Model': 'BERT', 'AUC_Score': auc_bert})
    
    return scores

def main():
    parser = argparse.ArgumentParser(description="Run NLP model training pipelines.")
    parser.add_argument(
        '--model',
        type=str,
        choices=['rnn', 'lstm', 'gru', 'bidirectional', 'bert', 'all'],
        required=True,
        help="The model to train. Use 'all' to train all models sequentially."
    )
    args = parser.parse_args()

    if args.model == 'rnn':
        train_rnn.main()
    elif args.model == 'lstm':
        train_lstm.main()
    elif args.model == 'gru':
        train_gru.main()
    elif args.model == 'bidirectional':
        train_bidirectional.main()
    elif args.model == 'bert':
        train_bert.main()
    elif args.model == 'all':
        results = run_all_models()
        results_df = pd.DataFrame(results)
        print("\n\n" + "="*50)
        print("FINAL MODEL PERFORMANCE COMPARISON")
        print("="*50)
        print(results_df.to_string(index=False))

if __name__ == '__main__':
    main()