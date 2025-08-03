from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

mushrooms_app = FastAPI()

class MushroomSchema(BaseModel):
    cap_shape: str
    cap_surface: str
    cap_color: str
    bruises: str
    odor: str
    gill_attachment: str
    gill_spacing: str
    gill_size: str
    gill_color: str
    stalk_shape: str
    stalk_root: str
    stalk_surface_above_ring: str
    stalk_surface_below_ring: str
    stalk_color_above_ring: str
    stalk_color_below_ring: str
    veil_type: str
    veil_color: str
    ring_number: str
    ring_type: str
    spore_print_color: str
    population: str
    habitat: str

@mushrooms_app.post('/predict_mushroom/')
async def predict_mushroom(mushroom: MushroomSchema):
    data = mushroom.dict()
    features = []

    features += [1 if data['cap_shape'] == 'x' else 0]
    features += [1 if data['cap_surface'] == 's' else 0]
    features += [1 if data['cap_color'] == 'n' else 0]
    features += [1 if data['bruises'] == 't' else 0]
    features += [1 if data['odor'] == 'p' else 0]
    features += [1 if data['gill_attachment'] == 'f' else 0]
    features += [1 if data['gill_spacing'] == 'w' else 0]
    features += [1 if data['gill_size'] == 'b' else 0]
    features += [1 if data['gill_color'] == 'k' else 0]
    features += [1 if data['stalk_shape'] == 'e' else 0]
    features += [1 if data['stalk_root'] == 'b' else 0]
    features += [1 if data['stalk_surface_above_ring'] == 'k' else 0]
    features += [1 if data['stalk_surface_below_ring'] == 'k' else 0]
    features += [1 if data['stalk_color_above_ring'] == 'w' else 0]
    features += [1 if data['stalk_color_below_ring'] == 'w' else 0]
    features += [1 if data['veil_type'] == 'p' else 0]
    features += [1 if data['veil_color'] == 'w' else 0]
    features += [1 if data['ring_number'] == 'o' else 0]
    features += [1 if data['ring_type'] == 'p' else 0]
    features += [1 if data['spore_print_color'] == 'k' else 0]
    features += [1 if data['population'] == 's' else 0]
    features += [1 if data['habitat'] == 'u' else 0]

    scaled = scaler.transform([features])
    prediction = model.predict(scaled)[0]
    probability = model.predict_proba(scaled)[0][1]

    return {"is_poisonous": bool(prediction), "probability": round(probability, 2)}


if __name__ == '__main__':
    uvicorn.run(mushrooms_app, host='127.0.0.1', port=8050)

