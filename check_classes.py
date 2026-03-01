import tensorflow as tf

train_ds = tf.keras.utils.image_dataset_from_directory('data/train')
print("Actual Class Names from tf.data:", train_ds.class_names)
