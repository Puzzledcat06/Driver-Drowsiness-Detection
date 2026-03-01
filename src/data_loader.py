import tensorflow as tf
import yaml
from pathlib import Path

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

# Phase 2.2: Data Augmentation Layer
def get_augmentation_layer():
    """
    Returns a tf.keras.Sequential layer for data augmentation.
    Includes industry additions like contrast and zoom.
    """
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1),
        tf.keras.layers.RandomBrightness(0.1),
        # Note: Gaussian Noise can be added as a custom layer or during mapping,
        # Keras currently has tf.keras.layers.GaussianNoise which is active only during training.
        tf.keras.layers.GaussianNoise(0.01)
    ])

def prepare_dataset(ds, img_size, batch_size, augment=False):
    """
    Phase 2.3: tf.data Pipeline
    Applies normalization, optional augmentation, and optimizes with cache/prefetch.
    """
    # Resize and normalize scale to [0,1]
    rescale_layer = tf.keras.Sequential([
        tf.keras.layers.Resizing(img_size[0], img_size[1]),
        tf.keras.layers.Rescaling(1./255)
    ])
    
    # 1. Map resizing & rescaling
    ds = ds.map(lambda x, y: (rescale_layer(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    
    # 2. Cache before augmentation so we don't reload images from disk
    ds = ds.cache()
    
    if augment:
        aug_layer = get_augmentation_layer()
        # 3. Apply augmentation maps only on training set
        ds = ds.map(lambda x, y: (aug_layer(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
        
    # 4. Prefetch for performance
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return ds

def create_data_loaders(config_path="configs/config.yaml"):
    """
    Creates and returns the train, validation, and test tf.data.Datasets
    """
    config = load_config(config_path)
    img_size = tuple(config['data']['image_size'])
    batch_size = config['data']['batch_size']
    
    # Load raw datasets from directories
    train_ds = tf.keras.utils.image_dataset_from_directory(
        config['data']['train_dir'],
        labels='inferred',
        label_mode='categorical',
        batch_size=batch_size,
        image_size=img_size,
        shuffle=True
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        config['data']['val_dir'],
        labels='inferred',
        label_mode='categorical',
        batch_size=batch_size,
        image_size=img_size,
        shuffle=False
    )
    
    test_ds = tf.keras.utils.image_dataset_from_directory(
        config['data']['test_dir'],
        labels='inferred',
        label_mode='categorical',
        batch_size=batch_size,
        image_size=img_size,
        shuffle=False
    )
    
    # Apply pipeline (Phase 2.3)
    train_ds = prepare_dataset(train_ds, img_size, batch_size, augment=True)
    val_ds = prepare_dataset(val_ds, img_size, batch_size, augment=False)
    test_ds = prepare_dataset(test_ds, img_size, batch_size, augment=False)
    
    return train_ds, val_ds, test_ds
