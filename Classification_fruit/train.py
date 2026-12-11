
import tensorflow as tf
import numpy as np
import os
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

# =========================================================
# PARAMÈTRES
# =========================================================

# Chemins des dossiers
CHEMIN_PROJET = "/home/hasina/environement python/Classification_fruit"

DOSSIER_TRAIN = os.path.join(CHEMIN_PROJET, "Training")
DOSSIER_TEST = os.path.join(CHEMIN_PROJET, "Test")
DOSSIER_MODELE = os.path.join(CHEMIN_PROJET, "Modele")

# Paramètres du modèle
TAILLE_IMAGE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 50

# Reproductibilité
SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

# Création du dossier de sauvegarde
os.makedirs(DOSSIER_MODELE, exist_ok=True)


# =========================================================
# 1. CHARGEMENT DES DONNÉES
# =========================================================

print("\n===== CHARGEMENT DES DONNÉES =====")

# 80% pour l'entraînement
dataset_train = tf.keras.utils.image_dataset_from_directory(
    DOSSIER_TRAIN,
    image_size=TAILLE_IMAGE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    label_mode="int"
)

# 20% pour la validation
dataset_validation = tf.keras.utils.image_dataset_from_directory(
    DOSSIER_TRAIN,
    image_size=TAILLE_IMAGE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    label_mode="int"
)

# Données de test
dataset_test = tf.keras.utils.image_dataset_from_directory(
    DOSSIER_TEST,
    image_size=TAILLE_IMAGE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="int"
)

# Récupération des classes
classes = dataset_train.class_names

print("\nClasses détectées :")
print(classes)

NOMBRE_CLASSES = len(classes)

# Vérification des classes
if classes != ["Apple", "Cherry", "Tomato"]:
    raise ValueError("Les classes attendues sont Apple, Cherry et Tomato.")


# =========================================================
# 2. OPTIMISATION DU CHARGEMENT
# =========================================================

AUTOTUNE = tf.data.AUTOTUNE

dataset_train = dataset_train.prefetch(AUTOTUNE)
dataset_validation = dataset_validation.prefetch(AUTOTUNE)
dataset_test = dataset_test.prefetch(AUTOTUNE)


# =========================================================
# 3. AUGMENTATION DES DONNÉES
# =========================================================

# Générer des variations des images pour aider
# le modèle à mieux généraliser.

augmentation = models.Sequential([

    layers.RandomFlip("horizontal"),

    layers.RandomRotation(0.10),

    layers.RandomZoom(0.10),

    layers.RandomContrast(0.10)

])


# =========================================================
# 4. CONSTRUCTION DU MODÈLE CNN
# =========================================================

modele = models.Sequential([

    # Entrée : image RGB de 128 x 128
    layers.Input(shape=(128, 128, 3)),

    # Augmentation des images
    augmentation,

    # Normalisation des pixels entre 0 et 1
    layers.Rescaling(1./255),

    # Première couche convolutionnelle
    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    # Deuxième couche convolutionnelle
    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    # Troisième couche convolutionnelle
    layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    # Réduction des caractéristiques
    layers.GlobalAveragePooling2D(),

    # Couche Dense
    layers.Dense(
        128,
        activation="relu"
    ),

    # Réduction du surapprentissage
    layers.Dropout(0.4),

    # SORTIE : 3 NEURONES AVEC SOFTMAX
    layers.Dense(
        NOMBRE_CLASSES,
        activation="softmax"
    )

])


# =========================================================
# 5. COMPILATION
# =========================================================

modele.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    # Adapté aux labels entiers : 0, 1 et 2
    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)


# =========================================================
# 6. RÉSUMÉ DU MODÈLE
# =========================================================

print("\n===== RÉSUMÉ DU MODÈLE =====")

modele.summary()


# =========================================================
# 7. CALLBACKS
# =========================================================

# Arrêter si la validation ne s'améliore plus
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=7,
    restore_best_weights=True
)

# Réduire le learning rate si nécessaire
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=0.00001
)

# Sauvegarder le meilleur modèle
checkpoint = ModelCheckpoint(
    os.path.join(DOSSIER_MODELE, "best_model.keras"),
    monitor="val_accuracy",
    save_best_only=True
)


# =========================================================
# 8. ENTRAÎNEMENT
# =========================================================

print("\n===== ENTRAÎNEMENT =====")

historique = modele.fit(

    dataset_train,

    validation_data=dataset_validation,

    epochs=EPOCHS,

    callbacks=[
        early_stop,
        reduce_lr,
        checkpoint
    ]

)


# =========================================================
# 9. CHARGEMENT DU MEILLEUR MODÈLE
# =========================================================

modele = tf.keras.models.load_model(
    os.path.join(DOSSIER_MODELE, "best_model.keras")
)


# =========================================================
# 10. ÉVALUATION
# =========================================================

print("\n===== ÉVALUATION =====")

test_loss, test_accuracy = modele.evaluate(dataset_test)

print("\nRésultats :")

print(f"Test Loss     : {test_loss:.4f}")

print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

if test_accuracy >= 0.95:
    print("\nOBJECTIF ATTEINT : 95%")
else:
    print("\nOBJECTIF NON ATTEINT : 95%")


# =========================================================
# 11. EXPORTATION H5
# =========================================================

chemin_h5 = os.path.join(
    DOSSIER_MODELE,
    "fruit_classifier.h5"
)

modele.save(
    chemin_h5,
    include_optimizer=False
)

print("\nModèle exporté :", chemin_h5)


# =========================================================
# 12. COURBES D'APPRENTISSAGE
# =========================================================

plt.figure(figsize=(12, 5))

# Accuracy
plt.subplot(1, 2, 1)

plt.plot(
    historique.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    historique.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Évolution de l'Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()


# Loss
plt.subplot(1, 2, 2)

plt.plot(
    historique.history["loss"],
    label="Training Loss"
)

plt.plot(
    historique.history["val_loss"],
    label="Validation Loss"
)

plt.title("Évolution de la Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(DOSSIER_MODELE, "resultats.png")
)

plt.show()

print("\n===== FIN DU PROGRAMME =====")
