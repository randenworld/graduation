import tensorflow as tf
from tensorflow.keras import layers, Model

def conv3d_block(inputs, out_channels, bottleneck=False, use_dropout=False, dropout_rate=0.2):
    x = layers.Conv3D(out_channels // 2, kernel_size=3, kernel_initializer='he_normal', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    if use_dropout:
        x = layers.SpatialDropout3D(dropout_rate)(x)

    x = layers.Conv3D(out_channels, kernel_size=3, kernel_initializer='he_normal', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    if use_dropout:
        x = layers.SpatialDropout3D(dropout_rate)(x)

    if not bottleneck:
        pooled = layers.MaxPooling3D(pool_size=2, strides=2)(x)
        return pooled, x
    else:
        return x, None

def upconv3d_block(inputs, residual, out_channels, last_layer=False, num_classes=None):
    x = layers.Conv3DTranspose(out_channels, kernel_size=2, strides=2, padding='same')(inputs)

    if residual is not None:
        x = layers.Concatenate()([x, residual])

    x = layers.Conv3D(out_channels, kernel_size=3, kernel_initializer='he_normal', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv3D(out_channels, kernel_size=3, kernel_initializer='he_normal', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    if last_layer:
        x = layers.Conv3D(num_classes, kernel_size=1, activation="sigmoid")(x)  # logits, softmax 加在 loss 中
    return x

def build_unet3d(input_shape, num_classes, base_filters=32, use_dropout=False):
    inputs = layers.Input(shape=input_shape)

    # Encoder
    x, res1 = conv3d_block(inputs, base_filters, use_dropout=use_dropout)
    x, res2 = conv3d_block(x, base_filters*2, use_dropout=use_dropout)
    x, res3 = conv3d_block(x, base_filters*4, use_dropout=use_dropout)

    # Bottleneck
    x, _ = conv3d_block(x, base_filters*8, bottleneck=True, use_dropout=use_dropout)

    # Decoder
    x = upconv3d_block(x, res3, base_filters*4)
    x = upconv3d_block(x, res2, base_filters*2)
    x = upconv3d_block(x, res1, base_filters, last_layer=True, num_classes=num_classes)

    model = Model(inputs=inputs, outputs=x)
    return model
