from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import cv2
import numpy as np
from ultralytics import YOLO
import requests
import unicodedata

API_KEY = "ecde601cfbe743c18b9719a3afe99a0b"

app = FastAPI()

# Cargar modelo YOLO (usa best.pt si lo entrenaste)
model = YOLO("yolov8n.pt")


# ======== Conversión / traducción ========

MEXICAN_TO_ENGLISH = {
    # Frutas
    'manzana': 'apple', 'platano': 'banana', 'naranja': 'orange', 'limon': 'lemon',
    'lima': 'lime', 'mango': 'mango', 'piña': 'pineapple', 'sandia': 'watermelon',
    'melon': 'cantaloupe', 'fresa': 'strawberry', 'uva': 'grape', 'guayaba': 'guava',
    'papaya': 'papaya', 'cereza': 'cherry', 'durazno': 'peach', 'pera': 'pear',
    'kiwi': 'kiwi', 'aguacate': 'avocado',

    # Verduras
    'tomate': 'tomato', 'cebolla': 'onion', 'ajo': 'garlic', 'chile': 'chili pepper',
    'chile verde': 'green chili', 'jalapeno': 'jalapeño', 'serrano': 'serrano pepper',
    'pimiento': 'bell pepper', 'pepino': 'cucumber', 'lechuga': 'lettuce',
    'espinaca': 'spinach', 'acelga': 'chard', 'calabaza': 'pumpkin',
    'calabacita': 'zucchini', 'brocoli': 'broccoli', 'coliflor': 'cauliflower',
    'rabano': 'radish', 'cebollin': 'scallion', 'cilantro': 'cilantro',
    'epazote': 'epazote', 'hierba santa': 'hoja santa', 'nopal': 'cactus',

    # Legumbres y granos
    'frijoles': 'black beans', 'frijol': 'black bean', 'frijoles negros': 'black beans',
    'frijoles bayos': 'pinto beans', 'lentejas': 'lentils', 'garbanzos': 'chickpeas',
    'maiz': 'corn', 'elote': 'corn', 'harina de maiz': 'corn flour', 'masa': 'corn dough',
    'tortilla': 'tortilla', 'tortilla de maiz': 'corn tortilla',
    'tortilla de harina': 'flour tortilla', 'arroz': 'rice', 'quinoa': 'quinoa',

    # Carnes y lácteos
    'pollo': 'chicken', 'res': 'beef', 'carne': 'beef', 'cerdo': 'pork',
    'chorizo': 'chorizo sausage', 'longaniza': 'longaniza sausage', 'pescado': 'fish',
    'camaron': 'shrimp', 'huevo': 'egg', 'huevos': 'eggs', 'queso': 'cheese',
    'queso fresco': 'fresh cheese', 'queso panela': 'panela cheese',
    'queso oaxaca': 'oaxaca cheese', 'queso cotija': 'cotija cheese',
    'suero': 'buttermilk', 'crema': 'sour cream', 'lomo': 'pork loin',
    'costilla': 'pork ribs', 'leche': 'milk', 'yogur': 'yogurt', 'mantequilla': 'butter',

    # Otros
    'pan': 'bread', 'sal': 'salt', 'azucar': 'sugar', 'aceite': 'oil',
    'vinagre': 'vinegar', 'soya': 'soy sauce', 'miel': 'honey', 'agua': 'water',
    'cafe': 'coffee', 'te': 'tea', 'frijoles refritos': 'refried beans',
    'churros': 'churros', 'tamales': 'tamales', 'mole': 'mole sauce',
    'pulpo': 'octopus', 'chapulines': 'grasshoppers', 'cuitlacoche': 'corn truffle',
    'jicama': 'jicama', 'horchata': 'horchata', 'atole': 'atole',
    'chocolate caliente': 'hot chocolate'
}

def normalize(text):
    text = text.lower().strip()
    text = ''.join(c for c in unicodedata.normalize('NFD', text)
                   if unicodedata.category(c) != 'Mn')
    return text

def translate(food):
    f = normalize(food)
    return MEXICAN_TO_ENGLISH.get(f, f)


# ======== API Spoonacular ========

def get_nutrition(food_eng):
    search = requests.get(
        "https://api.spoonacular.com/food/ingredients/search",
        params={"query": food_eng, "number": 1, "apiKey": API_KEY}
    ).json()

    if not search.get("results"):
        return None

    id = search["results"][0]["id"]
    data = requests.get(
        f"https://api.spoonacular.com/food/ingredients/{id}/information",
        params={"apiKey": API_KEY, "amount": 100, "unit": "grams"}
    ).json()

    nutrients = data.get("nutrition", {}).get("nutrients", [])

    info = {
        "name": data.get("name", food_eng),
        "calories": next((n["amount"] for n in nutrients if n["name"] == "Calories"), 0),
        "protein": next((n["amount"] for n in nutrients if n["name"] == "Protein"), 0),
        "fat": next((n["amount"] for n in nutrients if n["name"] == "Fat"), 0),
        "carbs": next((n["amount"] for n in nutrients if n["name"] == "Carbohydrates"), 0),
        "fiber": next((n["amount"] for n in nutrients if n["name"] == "Fiber"), 0),
        "sugar": next((n["amount"] for n in nutrients if n["name"] == "Sugars"), 0)
    }

    return info


def get_recipes(ingredients_eng):
    url = "https://api.spoonacular.com/recipes/findByIngredients"
    res = requests.get(
        url,
        params={
            "ingredients": ",".join(ingredients_eng),
            "apiKey": API_KEY,
            "number": 3,
            "language": "es"
        }
    )
    return res.json()


# ======== YOLO ========

def detect_food(image_bytes):
    npimg = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    results = model(img)
    names = model.names

    foods = []

    for r in results:
        for box in r.boxes:
            id = int(box.cls[0])
            food = names[id].lower()
            conf = float(box.conf[0])

            if conf > 0.6:
                foods.append(food)

    return list(set(foods))


# ======== ENDPOINT PARA ANDROID ========

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    # 1. Leer imagen
    img_bytes = await file.read()

    # 2. Detectar alimentos
    detected = detect_food(img_bytes)

    if not detected:
        return JSONResponse({"error": "No se detectó ningún alimento"}, status_code=400)

    # 3. Traducir
    translated = [translate(f) for f in detected]

    # 4. Nutrición
    nutrition = [get_nutrition(f) for f in translated]

    # 5. Recetas
    recipes = get_recipes(translated)

    # 6. Respuesta completa para Android
    return {
        "detected": detected,
        "translated": translated,
        "nutrition": nutrition,
        "recipes": recipes
    }
