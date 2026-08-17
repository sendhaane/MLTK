
import tensorflow as tf

from mltk.core.model import (
    MltkModel,
    TrainMixin,
    ImageDatasetMixin,
    EvaluateClassifierMixin
)

from mltk.core.preprocess.image.parallel_generator import (
    ParallelImageDataGenerator
)


class GarbageClassificationModel(
    MltkModel,
    TrainMixin,
    ImageDatasetMixin,
    EvaluateClassifierMixin
):
    pass


my_model = GarbageClassificationModel()


# Model information
my_model.version = 1

my_model.description = (
    "Garbage Classification - 5 Class CNN"
)


# Training configuration
my_model.epochs = 20
my_model.batch_size = 32

my_model.optimizer = "adam"

my_model.loss = "categorical_crossentropy"

my_model.metrics = ["accuracy"]


# Dataset configuration
my_model.dataset = (
    r"D:\Benchmark_EUR\Garbage classification"
)

my_model.class_mode = "categorical"

my_model.classes = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic"
]

my_model.input_shape = (96, 96, 3)

my_model.validation_split = 0.2


# Data generator
my_model.datagen = ParallelImageDataGenerator(
    cores=0.35,
    max_batches_pending=16,
    validation_split=0.2
)


# Model architecture
def my_model_builder(model):

    inputs = tf.keras.Input(
        shape=model.input_shape
    )

    x = tf.keras.layers.Conv2D(
        16,
        (3, 3),
        padding="same",
        activation="relu"
    )(inputs)

    x = tf.keras.layers.MaxPooling2D(
        (2, 2)
    )(x)

    x = tf.keras.layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu"
    )(x)

    x = tf.keras.layers.MaxPooling2D(
        (2, 2)
    )(x)

    x = tf.keras.layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu"
    )(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    outputs = tf.keras.layers.Dense(
        model.n_classes,
        activation="softmax"
    )(x)

    keras_model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs
    )

    keras_model.compile(
        loss=model.loss,
        optimizer=model.optimizer,
        metrics=model.metrics
    )

    return keras_model


my_model.build_model_function = my_model_builder
