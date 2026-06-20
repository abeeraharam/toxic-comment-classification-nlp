# config.py

# File Paths
TRAIN_DATA_PATH = '/media/muhammad-usama/Games/Practice Projects/toxic_Comment/jigsaw-toxic-comment-train.csv'
VALIDATION_DATA_PATH = '/media/muhammad-usama/Games/Practice Projects/toxic_Comment/validation.csv'
TEST_DATA_PATH = '/media/muhammad-usama/Games/Practice Projects/toxic_Comment/test.csv'
GLOVE_EMBEDDING_PATH = '/media/muhammad-usama/Games/Practice Projects/toxic_Comment/glove.840B.300d.txt'

# Data Parameters
TRAIN_SUBSET_SIZE = 12000  # As per notebook: train.loc[:12000,:]
VALIDATION_SPLIT = 0.2
RANDOM_STATE = 42

# Model Parameters (for RNN-based models)
MAX_LEN = 1500  # Based on notebook's max comment length analysis and padding
EMBEDDING_DIM = 300  # To match GloVe embeddings
RNN_UNITS = 100
EPOCHS = 5
BATCH_SIZE = 64  # Base batch size, will be scaled by number of TPU replicas

# BERT Model Parameters
BERT_MODEL_NAME = 'bert-base-multilingual-cased'
BERT_MAX_LEN = 128 # Standard for many BERT applications