import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Modeli yükle
model = load_model("model.h5", compile=False)

# Sınıf isimleri
class_names = [
    "apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio", "beef_tartare",
    "beet_salad", "beignets", "bibimbap", "bread_pudding", "breakfast_burrito",
    "bruschetta", "caesar_salad", "cannoli", "caprese_salad", "carrot_cake",
    "ceviche", "cheesecake", "cheese_plate", "chicken_curry", "chicken_quesadilla",
    "chicken_wings", "chocolate_cake", "chocolate_mousse", "churros", "clam_chowder",
    "club_sandwich", "crab_cakes", "creme_brulee", "croque_madame", "cup_cakes",
    "deviled_eggs", "donuts", "dumplings", "edamame", "eggs_benedict",
    "escargots", "falafel", "filet_mignon", "fish_and_chips", "foie_gras",
    "french_fries", "french_onion_soup", "french_toast", "fried_calamari", "fried_rice",
    "frozen_yogurt", "garlic_bread", "gnocchi", "greek_salad", "grilled_cheese_sandwich",
    "grilled_salmon", "guacamole", "gyoza", "hamburger", "hot_and_sour_soup",
    "hot_dog", "huevos_rancheros", "hummus", "ice_cream", "lasagna",
    "lobster_bisque", "lobster_roll_sandwich", "macaroni_and_cheese", "macarons", "miso_soup",
    "mussels", "nachos", "omelette", "onion_rings", "oysters",
    "pad_thai", "paella", "pancakes", "panna_cotta", "peking_duck",
    "pho", "pizza", "pork_chop", "poutine", "prime_rib",
    "pulled_pork_sandwich", "ramen", "ravioli", "red_velvet_cake", "risotto",
    "samosa", "sashimi", "scallops", "seaweed_salad", "shrimp_and_grits",
    "spaghetti_bolognese", "spaghetti_carbonara", "spring_rolls", "steak", "strawberry_shortcake",
    "sushi", "tacos", "takoyaki", "tiramisu", "tuna_tartare", "waffles"
]

def tahmin_et(resim_yolu):
    img = image.load_img(resim_yolu, target_size=(224, 224))
    img_array = image.img_to_array(img)               # -> (224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)     # -> (1, 224, 224, 3)
    img_array = img_array / 255.0

    tahmin = model.predict(img_array)[0]              # -> (101,)
    en_yuksek = np.argmax(tahmin)
    return class_names[en_yuksek], tahmin[en_yuksek] * 100


def resim_sec():
    dosya_yolu = filedialog.askopenfilename()
    if dosya_yolu:
        img = Image.open(dosya_yolu).resize((224, 224))
        img_tk = ImageTk.PhotoImage(img)
        panel.config(image=img_tk)
        panel.image = img_tk

        etiket, oran = tahmin_et(dosya_yolu)
        sonuc_label.config(text=f"Tahmin: {etiket.replace('_', ' ').title()} (%{oran:.2f})")

# GUI kurulumu
pencere = tk.Tk()
pencere.title("Yemek Tahmin Uygulaması")

panel = tk.Label(pencere)
panel.pack()

btn = tk.Button(pencere, text="Resim Seç", command=resim_sec)
btn.pack(pady=10)

sonuc_label = tk.Label(pencere, text="", font=("Arial", 14))
sonuc_label.pack()

pencere.mainloop()
