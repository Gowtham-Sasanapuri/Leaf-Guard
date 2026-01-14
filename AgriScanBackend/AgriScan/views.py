from django.shortcuts import render
from django.http import HttpResponse
from .models import AnalyzedResults
from rest_framework.decorators import api_view
from rest_framework.response import Response
import torch
from .ml.Model import Model
import json
from pathlib import Path
from google import genai
import numpy as np
import cv2 as cv
from torchvision.transforms import v2

API_KEY = "AIzaSyCliDJfCgzw1hPb3gxLG2ZD4csvB8XXlsI"

client = genai.Client(api_key=API_KEY)

BASE_DIR = Path(__file__).resolve().parent
LABELS_PATH = BASE_DIR / "ml" / "Plant_diseases.json"

with open(LABELS_PATH,"r") as f:
    class_to_inx = json.load(f)

num_labels = len(class_to_inx)

index_to_class = {v: k for k, v in class_to_inx.items()}

transformer = v2.Compose([
    v2.ToImage(),
    v2.Resize((224,224)),
    v2.ToDtype(torch.float32,scale=True),
    v2.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

ckpt_path = r"C:\projects\plant_app\plant_disease_model3.pth"

model = Model(num_labels=num_labels)
checkpoint = torch.load(ckpt_path, map_location="cpu")
model.load_state_dict(checkpoint["model_state"])
model.eval()


@api_view(["POST"])
def Analyze(request):
    print("file received")
    img_file = request.FILES.get("leaf_img")
    print(">>>>",img_file)
    if not img_file : 
        return Response({
            "success" : False,
            "message" : "Image File Disturbance"
        })
    file_bytes = np.frombuffer(img_file.read(),np.uint8)
    img = cv.imdecode(file_bytes,cv.IMREAD_COLOR)
    img = cv.cvtColor(img,cv.COLOR_BGR2RGB)
    img = transformer(img)
    img = img.unsqueeze(0)
    print(img.shape,"#####")
    with torch.no_grad():
        logits = model(img)
        probs = torch.softmax(logits,dim=1)
        confidence,index = torch.max(probs,dim=1)
        index = index.item()
        confidence = confidence.item()
        disease = index_to_class[index]

    prompt =f"""
You are an agricultural expert assisting a plant disease detection system.

Detected plant disease:
{disease}

Model confidence score:
{confidence:.2f}

Tasks:
1. Provide a brief description (2–3 sentences) explaining what the disease is and how it affects the plant by keeping the heading Description about the disease.
2. List exactly 7 clear and practical prevention methods for the detected disease.

Rules:
- Use plain, farmer-friendly language
- The description must be short and factual
- Prevention methods must be in bullet points
- Be concise and actionable
- Do not repeat points
- Do not include diagnosis steps or symptoms lists

Confidence handling:
- If confidence is below 0.60, phrase both the description and prevention advice cautiously and include one brief note that the disease detection may be uncertain.
- If confidence is 0.60 or higher, provide direct and confident guidance without mentioning uncertainty.
"""

    
    try:
        response = client.models.generate_content(
        model = "gemini-2.5-flash",
        contents=prompt,
        )
    
        prevention_text = response.text

    except Exception as e : 
        return Response({
            "success": False,
            "error": f"AI service quota exceeded. Please try again later.{e}",
            "disease": disease,
            "confidence_score": confidence,
        })


    Database = AnalyzedResults()

    Database.Image = img_file
    Database.DiseaseName = disease
    Database.ConfidenceScore = confidence
    Database.Preventions = prevention_text

    Database.save()

    print("data stored")

    return Response({
        "success" : True,
        "data" : prevention_text,
        "confidence_score" : confidence,
        "disease" : disease
    })

    

@api_view(["GET"])
def Test(request):
    return Response({
        "status" : "completed"
    })
# Create your views here.

# py manage.py runserver 0.0.0.0:8000  -- starting the server

