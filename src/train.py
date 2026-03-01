import os
import yaml
import tensorflow as tf
from data_loader import create_data_loaders
from models.custom_cnn import build_custom_cnn
from models.mobilenet import build_mobilenetv2, unfreeze_mobilenetv2_layers
from utils import set_seed

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def get_callbacks(filepath):
    """
    Industry standard callbacks:
    - EarlyStopping: Stops if no improvement after 5 epochs.
    - ReduceLROnPlateau: Lowers learning rate if plateaued for 3 epochs.
    - ModelCheckpoint: Saves the best model weights.
    """
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True, verbose=1
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1
    )
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=filepath,
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    return [early_stop, reduce_lr, checkpoint]

def train_custom_cnn(train_ds, val_ds, config):
    print("\\n--- Training Phase 3A: Custom CNN ---")
    model = build_custom_cnn(
        input_shape=tuple(config['data']['image_size']) + (3,),
        num_classes=len(config['data']['classes'])
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['model']['learning_rate']),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = get_callbacks(config['model']['custom_cnn_path'])
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config['model']['epochs'],
        callbacks=callbacks
    )
    return model, history

def train_mobilenet(train_ds, val_ds, config):
    print("\\n--- Training Phase 3B: MobileNetV2 (Transfer Learning) ---")
    model, base_model = build_mobilenetv2(
        input_shape=tuple(config['data']['image_size']) + (3,),
        num_classes=len(config['data']['classes'])
    )
    
    # 1. Train head only
    print("-> Training Head...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['model']['learning_rate']),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks_head = get_callbacks(config['model']['mobilenet_path'])
    
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10, # Train head for fewer epochs before fine-tuning
        callbacks=callbacks_head
    )
    
    # 2. Fine Tune Last N Layers
    print("\\n-> Fine Tuning Last Layers...")
    model = unfreeze_mobilenetv2_layers(
        model, base_model, num_layers=config['model']['fine_tune_layers']
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['model']['fine_tune_lr']), # Lower LR
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks_ft = get_callbacks(config['model']['mobilenet_path'].replace(".h5", "_ft.h5"))
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config['model']['epochs'],
        callbacks=callbacks_ft
    )
    
    # Ensure final weights are saved back properly to mobilenetv2.h5 if desired, 
    # but we will stick to the ft version or save explicitly.
    model.save(config['model']['mobilenet_path'])
    return model, history

if __name__ == "__main__":
    set_seed(42)
    config = load_config()
    train_ds, val_ds, _ = create_data_loaders()
    
    # Train Custom CNN if it doesn't exist or is empty
    cnn_path = config['model']['custom_cnn_path']
    if not os.path.exists(cnn_path) or os.path.getsize(cnn_path) == 0:
        cnn_model, cnn_history = train_custom_cnn(train_ds, val_ds, config)
    else:
        print(f"Skipping Custom CNN training, {cnn_path} already exists.")
    
    # Train MobileNet if it doesn't exist or is empty
    mobilenet_path = config['model']['mobilenet_path']
    if not os.path.exists(mobilenet_path) or os.path.getsize(mobilenet_path) == 0:
        mobilenet_model, mobilenet_history = train_mobilenet(train_ds, val_ds, config)
    else:
        print(f"Skipping MobileNet training, {mobilenet_path} already exists.")
    
    print("Training complete! Run src/evaluate.py to evaluate models.")
