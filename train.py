import tensorflow as tf

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

# Debug to check if x data is between 0.0 and 1.0 and not 1.0 and 255.0
print(x_train.min(), x_train.max())
print(x_test.min(), x_test.max())

model = tf.keras.Sequential([
    # Telling the model, the size of each image
    tf.keras.Input(shape=(28, 28)),
    # Turns the 28 x 28 grid into one long line of numbers
    tf.keras.layers.Flatten(),

    # 128 neurons for learning: strokes, curves, patterns
    tf.keras.layers.Dense(128, activation="relu"),
    # 10 for each number, softmax turns there score into a probability that add to 100%
    tf.keras.layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer="adam", # Method for adjusting the weights adam is a relaible default
    loss="sparse_categorical_crossentropy", # How "wrong" each guess is. "Sparse" means your labels are plain numbers like 5, not lists
    metrics=["accuracy"], # Reports the percentage of correct guesses as it trains
)

# model.summary()

# traing it on the images, epochs = telling it how many times to go through the data set, 
# validation_split = tells Keras then holds back 10% of the training images (6,000) and checks accuracy on them after each epoch
model.fit(x_train, y_train, epochs=5, validation_split=0.1)

test_loss, test_acc= model.evaluate(x_test, y_test)

model.save("models/digit_model.keras")