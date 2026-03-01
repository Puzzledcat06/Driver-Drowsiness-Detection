import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

def build_mobilenetv2(input_shape=(224, 224, 3), num_classes=4):
    """
    Phase 3B: MobileNetV2 Transfer Learning implementation.
    Loads pretrained MobileNetV2, freezes the base layers, and adds a head.
    """
    # Load pretrained MobileNetV2
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    
    # Freeze the base model
    base_model.trainable = False
    
    inputs = tf.keras.Input(shape=input_shape)
    
    # Note: Our tf.data pipeline scales inputs to [0, 1].
    # MobileNetV2 expects [-1, 1], so we map [0, 1] to [-1, 1]
    scale_layer = layers.Rescaling(scale=2.0, offset=-1.0)
    x = scale_layer(inputs)
    
    # Pass inputs to the base model
    x = base_model(x, training=False)
    
    # Classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs, outputs)
    return model, base_model

def unfreeze_mobilenetv2_layers(model, base_model, num_layers=20):
    """
    Fine-tune the model by unfreezing the last `num_layers` of the base model.
    """
    base_model.trainable = True
    
    # Loop over all layers and freeze up to the fine tuning depth
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False
        
    return model
