import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models, utils, callbacks
from tensorflow.keras.datasets import mnist
from sklearn.metrics import classification_report, confusion_matrix


def load_csv_test(csv_path):
    df = pd.read_csv(csv_path)
    # Detect label column: common names
    label_col = None
    for name in ['label', 'digit', 'target', 'y']:
        if name in df.columns:
            label_col = name
            break
    if label_col is None:
        # assume first column is label
        label_col = df.columns[0]

    y = df[label_col].values.astype(int)
    X = df.drop(columns=[label_col]).values.astype('float32')
    # If pixels are in single column as space-separated, try to split
    if X.shape[1] == 1:
        X = np.stack(X[:,0].apply(lambda s: np.fromstring(s, sep=' '))).astype('float32')

    X = X.reshape((-1,28,28,1))
    X /= 255.0
    y_cat = utils.to_categorical(y, 10)
    return X, y, y_cat


def build_cnn(input_shape=(28,28,1), num_classes=10):
    model = models.Sequential()
    model.add(layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape))
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Conv2D(64, (3,3), activation='relu', padding='same'))
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Conv2D(128, (3,3), activation='relu', padding='same'))
    model.add(layers.Flatten())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dense(num_classes, activation='softmax'))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def plot_history(history, out_dir):
    plt.figure(figsize=(8,4))
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.legend()
    plt.title('Training history')
    plt.savefig(os.path.join(out_dir, 'training_history.png'))
    plt.close()


def main(csv_test_path='mnist_test.csv', out_dir='results_mnist', epochs=15, batch_size=128):
    os.makedirs(out_dir, exist_ok=True)

    # Load train from Keras and split train/val
    (x_train, y_train), (x_test_builtin, y_test_builtin) = mnist.load_data()
    x_train = x_train.astype('float32') / 255.0
    x_test_builtin = x_test_builtin.astype('float32') / 255.0
    x_train = x_train.reshape((-1,28,28,1))
    x_test_builtin = x_test_builtin.reshape((-1,28,28,1))

    y_train_cat = utils.to_categorical(y_train, 10)

    # Load provided CSV test if exists
    if os.path.exists(csv_test_path):
        X_csv, y_csv, y_csv_cat = load_csv_test(csv_test_path)
        test_X, test_y, test_y_cat = X_csv, y_csv, y_csv_cat
    else:
        test_X, test_y, test_y_cat = x_test_builtin, y_test_builtin, utils.to_categorical(y_test_builtin,10)

    # Further split train into train/val
    val_split = 0.1
    val_size = int(len(x_train) * val_split)
    x_val = x_train[-val_size:]
    y_val = y_train_cat[-val_size:]
    x_train2 = x_train[:-val_size]
    y_train2 = y_train_cat[:-val_size]

    model = build_cnn()

    cb = [
        callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        callbacks.ModelCheckpoint(os.path.join(out_dir, 'mnist_cnn_best.h5'), save_best_only=True)
    ]

    history = model.fit(x_train2, y_train2, epochs=epochs, batch_size=batch_size,
                        validation_data=(x_val, y_val), callbacks=cb)

    # Save model
    model.save(os.path.join(out_dir, 'mnist_cnn_final.h5'))

    # Plot history
    plot_history(history, out_dir)

    # Evaluate on provided test set
    test_loss, test_acc = model.evaluate(test_X, test_y_cat, verbose=0)

    preds = model.predict(test_X)
    y_pred = np.argmax(preds, axis=1)

    # Classification report + confusion matrix
    report = classification_report(test_y, y_pred, digits=4)
    cm = confusion_matrix(test_y, y_pred)

    with open(os.path.join(out_dir, 'test_report.txt'), 'w', encoding='utf-8') as f:
        f.write(f'test_accuracy={test_acc:.6f}\n')
        f.write(f'test_loss={test_loss:.6f}\n')
        f.write('\nclassification_report:\n')
        f.write(report)

    np.savetxt(os.path.join(out_dir, 'confusion_matrix.csv'), cm, fmt='%d', delimiter=',')

    metrics = {'test_accuracy': float(test_acc), 'test_loss': float(test_loss)}
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    # Save model summary
    with open(os.path.join(out_dir, 'model_summary.txt'), 'w', encoding='utf-8') as f:
        model.summary(print_fn=lambda s: f.write(s + '\n'))

    print(f'Training completado. Test accuracy={test_acc:.4f}. Resultados en {out_dir}/')


if __name__ == '__main__':
    main()
