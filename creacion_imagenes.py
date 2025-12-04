
# -*- coding: utf-8 -*-


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from skimage import io
import skimage.color as skic 
from skimage.transform import resize
import seaborn as sns
from skimage.filters import gaussian

def vaciar_carpeta(carpeta):
    if os.path.exists(carpeta):
        for archivo in os.listdir(carpeta):
            ruta_archivo = os.path.join(carpeta, archivo)
            if os.path.isfile(ruta_archivo):
                os.remove(ruta_archivo)
    else:
        os.makedirs(carpeta)

def crear_imagen(division, grupos, Carpeta, df, Metodo):
    vaciar_carpeta(Carpeta)
    
    for i in range(grupos):
        os.makedirs(Carpeta, exist_ok=True)
        puntos = df.iloc[i*division : (i+1)*division]
        
        if Metodo == "Basico":
            plt.figure(figsize=(6,6))
            plt.scatter(puntos['I'], puntos['Q'], color="black", alpha=0.5)
            plt.xlim(-5,5)
            plt.ylim(-5,5)
        elif Metodo == "HeatMap":
            plt.figure(figsize=(0.64,0.64), dpi=100)
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
            plt.hist2d(puntos['I'], puntos['Q'], bins=64, cmap="hot")
        elif Metodo == "Hex":
            plt.figure(figsize=(0.64,0.64), dpi=100)
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
            plt.hexbin(puntos['I'], puntos['Q'], gridsize=64, cmap="hot")
        elif Metodo == "Densidad":
            plt.figure(figsize=(0.64,0.64), dpi=100)
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
            sns.kdeplot(x=puntos['I'], y=puntos['Q'], fill=True, levels=10, cmap="hot")
        elif Metodo == "RGBinning":
            I = puntos['I'].values
            Q = puntos['Q'].values
            H, xedges, yedges = np.histogram2d(I, Q, bins=64)
            H_norm = H / np.max(H)
            R = H_norm
            G = np.sqrt(H_norm)
            B = np.power(H_norm, 0.2)
            RGB = np.stack([R, G, B], axis=-1)
            plt.figure(figsize=(0.64,0.64), dpi=100)
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
            plt.imshow(
                np.flipud(RGB),           
                interpolation='nearest'
            )
            
        #plt.xlim(-5,5)
        #plt.ylim(-5,5)
        plt.axis('off')
        name = "constelacion" + str(i+1) + ".png"
        plt.savefig(name, dpi=100, pad_inches=0)
        img = plt.imread(name)
        
        # Si la imagen es RGB, aplicar por canal
        if img.ndim == 3:
            img_filtrada = np.zeros_like(img, dtype=float)
            for c in range(img.shape[2]):
                img_filtrada[:, :, c] = gaussian(img[:, :, c], sigma=1, truncate=1)
        else:
            img_filtrada = gaussian(img, sigma=1, truncate=1)
    
        ruta_destino = os.path.join(Carpeta, name)
        io.imsave(ruta_destino, (img*255).astype(np.uint8))
        plt.close()
        
    print("Imágenes generadas:", grupos)
    return None
    
def escalar(carpeta_origen, carpeta_destino, size_redimension, size_recorte):
    os.makedirs(carpeta_destino, exist_ok=True)
    imagenes = [f for f in os.listdir(carpeta_origen) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))]
    vaciar_carpeta(carpeta_destino)
    for nombre in imagenes:
        ruta_origen = os.path.join(carpeta_origen, nombre)
        ruta_destino = os.path.join(carpeta_destino, nombre)
        try:
            img = io.imread(ruta_origen)
            if img.ndim == 3 and img.shape[2] == 4:
                img = img[:, :, :3]  
            
            if img.ndim == 3:
                if np.array_equal(img[:, :, 0], img[:, :, 1]) and np.array_equal(img[:, :, 1], img[:, :, 2]):
                    img = img[:, :, 0] 
                    img = (img - np.min(img)) / (np.max(img) - np.min(img))
                else:
                    img = skic.rgb2gray(img)  
            
            img=resize(img, size_redimension, anti_aliasing=True, preserve_range=True)

            alto, ancho = img.shape[:2]
            nuevo_alto, nuevo_ancho = size_recorte
            inicio_y = (alto - nuevo_alto) // 2
            inicio_x = (ancho - nuevo_ancho) // 2
            img= img[inicio_y:inicio_y + nuevo_alto, inicio_x:inicio_x + nuevo_ancho]

            io.imsave(ruta_destino, (img*255).astype(np.uint8))
        except Exception as e:
            print(f"No se pudo procesar {nombre}: {e}")
    print(f"[{carpeta_origen}] Procesadas {len(imagenes)} imágenes -> {carpeta_destino}")


def correr_code(df, carpeta_resultante):
    #df = pd.read_csv("17GHz/16QAM_3x16GBd_consY23dB.csv")
    df.columns=['I','Q']
    df['I'] = pd.to_numeric(df['I'], errors='coerce')
    df['Q'] = pd.to_numeric(df['Q'], errors='coerce')
    rx_df = df.iloc[:,0] + 1j * df.iloc[:,1]
    sig_rx = np.real(rx_df) + 1j* np.imag(rx_df)
    
    division = 12000
    grupos = int(len(sig_rx) / division)
    
    CarpetaInicial = str(carpeta_resultante) + "/Inicial"
    CarpetaHP = str(carpeta_resultante) + "/HeatMap"
    CarpetaHex = str(carpeta_resultante) + "/Hex"
    CarpetaDen = str(carpeta_resultante) + "/Densidad"
    CarpetaRGBin = str(carpeta_resultante) + "/RGBin"
    
    CarpetaInicial_Escalada = str(carpeta_resultante) + "/Inicial-Escalada"
    CarpetaHP_Escalada = str(carpeta_resultante) + "/HeatMap-Escalada"
    CarpetaHex_Escalada = str(carpeta_resultante) + "/Hex-Escalada"
    CarpetaDen_Escalada = str(carpeta_resultante) + "/Densidad-Escalada"
    CarpetaRGBin_Escalada = str(carpeta_resultante) + "/RGBin-Escalada"
    
    crear_imagen(division, grupos, CarpetaInicial, df, "Basico")
    escalar(CarpetaInicial, CarpetaInicial_Escalada, size_redimension=(64, 64), size_recorte=(64, 64))
    
    crear_imagen(division, grupos, CarpetaHP, df, "HeatMap")
    #escalar(CarpetaHP, CarpetaHP_Escalada, size_redimension=(64, 64), size_recorte=(64, 64))
    
    crear_imagen(division, grupos, CarpetaHex, df, "Hex")
    #escalar(CarpetaHex, CarpetaHex_Escalada, size_redimension=(64, 64), size_recorte=(64, 64))

    #crear_imagen(division, grupos, CarpetaDen, df, "Densidad")
    #escalar(CarpetaDen, CarpetaDen_Escalada, size_redimension=(64, 64), size_recorte=(64, 64))
    
    crear_imagen(division, grupos, CarpetaRGBin, df, "RGBinning")
    #escalar(CarpetaRGBin, CarpetaRGBin_Escalada, size_redimension=(64, 64), size_recorte=(64, 64))
    
    
    
root_dir = "BasesDeDatos"  

for folder_name in os.listdir(root_dir):
        folder_path = os.path.join(root_dir, folder_name)

        if os.path.isdir(folder_path):
            print(f"Carpeta encontrada: {folder_name}")

            for file_name in os.listdir(folder_path):

                if file_name.lower().endswith(".csv"):
                    csv_path = os.path.join(folder_path, file_name)

                    df = pd.read_csv(csv_path)
                    print(f"  CSV leído: {file_name}")
                    
                    carpeta_padre = os.path.dirname(csv_path)          # BasesDeDatos/Carpeta1
                    nombre_archivo = os.path.splitext(file_name)[0]    # archivo1
                    carpeta_resultante = os.path.join(carpeta_padre, nombre_archivo)
                    os.makedirs(carpeta_resultante, exist_ok=True)


                    correr_code(df, carpeta_resultante)




