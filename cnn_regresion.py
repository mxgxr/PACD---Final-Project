# -*- coding: utf-8 -*-


import os
import re
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, Input, Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter


root_dir = "BasesDeDatos"
img_size = (64, 64)


carpetas_sin_solape = ["18GHz", "single_ch"]
carpetas_con_solape = ["15GHz", "15p5GHz", "16GHz", "16p5GHz", "17GHz", "17p6GHz"]
carpetas_excluir = []

#tipos_imagen = ["Inicial-Escalada", "HeatMap", "HeatMap-Escalada", "Hex", "Hex-Escalada", "Densidad", "Densidad-Escalada", "RGBin", "RGBin-Escalada"]

tipos_imagen = ["Inicial-Escalada", "HeatMap", "Hex", "RGBin"]


def extraer_osnr(nombre):
    patron = r"Y(\d+(?:\.\d+)?)dB"
    match = re.search(patron, nombre)
    if match:
        return float(match.group(1))
    return None

def extraer_sep_espectral(nombre):
    patron = r"(\d+(?:p\d+)?)GHz"
    match = re.search(patron, nombre)
    if match:
        valor = match.group(1).replace("p", ".")
        return float(valor)
    if nombre == "single_ch":
        return 0.0
    return None



def cargar_imagenes(root_dir, target_folder):
    X_img, X_osnr, y = [], [], []

    for banda in os.listdir(root_dir):
        banda_path = os.path.join(root_dir, banda)
        if not os.path.isdir(banda_path):
            continue

        if banda in carpetas_excluir:
            continue

        separacion = extraer_sep_espectral(banda)
        if separacion is None:
            continue

        for carpeta_osnr in os.listdir(banda_path):
            path_osnr = os.path.join(banda_path, carpeta_osnr)
            if not os.path.isdir(path_osnr):
                continue

            valor_osnr = extraer_osnr(carpeta_osnr)
            if valor_osnr is None:
                continue

            tipo_img_path = os.path.join(path_osnr, target_folder)
            if not os.path.isdir(tipo_img_path):
                continue

            for archivo in os.listdir(tipo_img_path):
                if archivo.lower().endswith((".png", ".jpg", ".jpeg")):
                    img_path = os.path.join(tipo_img_path, archivo)
                    img = load_img(img_path, target_size=img_size)
                    img = img_to_array(img) / 255.0

                    X_img.append(img)
                    X_osnr.append([valor_osnr])
                    y.append(separacion)

    return np.array(X_img), np.array(X_osnr), np.array(y)



def construir_modelo(img_size):
    
    input_img = Input(shape=(img_size[0], img_size[1], 3))

    x = layers.Conv2D(16, (3,3), activation='relu',
                      kernel_regularizer=tf.keras.regularizers.l2(1e-3))(input_img)
    x = layers.MaxPooling2D((2,2))(x)

    x = layers.Conv2D(32, (3,3), activation='relu',
                      kernel_regularizer=tf.keras.regularizers.l2(1e-3))(x)
    x = layers.MaxPooling2D((2,2))(x)

    x = layers.Flatten()(x)

    input_osnr = Input(shape=(1,))
    concat = layers.Concatenate()([x, input_osnr])

    h = layers.Dense(16, activation='relu',
                     kernel_regularizer=tf.keras.regularizers.l2(1e-3))(concat)
    h = layers.Dropout(0.2)(h)

    h = layers.Dense(8, activation='relu',
                     kernel_regularizer=tf.keras.regularizers.l2(1e-3))(h)
    #h = layers.Dropout(0.25)(h)

    output = layers.Dense(1, activation='sigmoid')(h)  
    
    model = Model(inputs=[input_img, input_osnr], outputs=output)
    
    
    
    model = Model(inputs=[input_img, input_osnr], outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"]      
    )
    
    

    return model



for tipo in tipos_imagen:

    print(f" Procesando tipo: {tipo}")
    save_dir = f"CNN_regresion_{tipo}"
    os.makedirs(save_dir, exist_ok=True)

    X_img, X_osnr, y = cargar_imagenes(root_dir, tipo)
    print("Total imágenes:", len(X_img))
    
    
    indices = np.arange(len(y))
    np.random.shuffle(indices)
    
    X_img = X_img[indices]
    X_osnr = X_osnr[indices]
    y = y[indices]


    y_min = y.min()
    y_max = y.max()
    y = (y - y_min) / (y_max - y_min) 
    
    X_osnr = (X_osnr - np.mean(X_osnr)) / np.std(X_osnr)
    num_bins = 20
    y_bins = np.floor(num_bins * (y - y.min()) / (y.max() - y.min()))
    y_bins = y_bins.astype(int)

    resultados = []
    k = 5
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    fold = 1
    
    

    for train_idx, test_idx in kf.split(X_img):
        print(f"FOLD {fold}")

        X_train_img, X_test_img = X_img[train_idx], X_img[test_idx]
        X_train_osnr, X_test_osnr = X_osnr[train_idx], X_osnr[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = construir_modelo(img_size)
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True
        )

        model.fit(
            [X_train_img, X_train_osnr],
            y_train,
            validation_split=0.2,
            epochs=100,
            batch_size=8,
            verbose=1,
            callbacks=[early_stop]
        )
        

        #y_pred = model.predict([X_test_img, X_test_osnr]).flatten()
        
        y_pred_norm = model.predict([X_test_img, X_test_osnr]).flatten()
        y_pred = y_pred_norm * (y_max - y_min) + y_min 

        
        y_test_ghz = y_test * (y_max - y_min) + y_min 

        rmse = np.sqrt(np.mean((y_pred - y_test_ghz) ** 2))
        mae = np.mean(np.abs(y_pred - y_test_ghz))
        r2 = r2_score(y_test_ghz, y_pred)

        
        resultados.append({
            "Fold": fold,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        })


        fold += 1


    df_result = pd.DataFrame(resultados)
    df_result.to_excel(os.path.join(save_dir, f"Resultados_regresion_{tipo}.xlsx"), index=False)



root_dir = os.getcwd()

excel_master = "Resultados_Globales_regresion_CNN.xlsx"
lista_dfs = []

print(root_dir)

for carpeta in os.listdir(root_dir):

    ruta_carpeta = os.path.join(root_dir, carpeta)


    if os.path.isdir(ruta_carpeta) and carpeta.startswith("CNN_regresion_"):

        tipo = carpeta.replace("CNN_regresion_", "") 


        nombre_excel = f"Resultados_regresion_{tipo}.xlsx"
        ruta_excel = os.path.join(ruta_carpeta, nombre_excel)

        if os.path.exists(ruta_excel):

            df = pd.read_excel(ruta_excel)
            df["Tipo_CNN"] = tipo
            lista_dfs.append(df)




if lista_dfs:
    df_master = pd.concat(lista_dfs, ignore_index=True)
    df_master.to_excel(excel_master, index=False)

