# utils/tpu_manager.py

import tensorflow as tf
# import tensorflow as tf
print("GPUs Available: ", tf.config.list_physical_devices('GPU'))

def get_strategy():
    """
    Detects and initializes the appropriate TensorFlow distribution strategy,
    prioritizing a single GPU if available. If no GPU is found, it defaults
    to the CPU.
    
    Returns:
        tf.distribute.Strategy: The distribution strategy.
    """
    # Check for available GPUs
    gpus = tf.config.list_physical_devices('GPU')
    
    if gpus:
        # If one or more GPUs are found, use OneDeviceStrategy to explicitly
        # target the first one. This is the recommended approach for single-GPU
        # training for code clarity and performance.
        print(f"Found {len(gpus)} GPU(s). Using OneDeviceStrategy to run on /gpu:0.")
        strategy = tf.distribute.OneDeviceStrategy(device="/gpu:0")
    else:
        # If no GPU is found, fall back to the default strategy.
        # This will automatically use the CPU.
        print("No GPU found. Using default strategy for CPU.")
        strategy = tf.distribute.get_strategy()
        
    print(f"Number of replicas: {strategy.num_replicas_in_sync}")
    return strategy