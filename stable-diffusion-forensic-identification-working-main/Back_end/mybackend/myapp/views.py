from django.http import HttpResponse, FileResponse, JsonResponse
from django.contrib.auth import authenticate, login, logout
from django.views.decorators.csrf import csrf_exempt
import requests
import os
import json
import shutil
import time
from openai import OpenAI
from .models import Criminal

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ✅ CORRECT way to use environment variables
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
REPLICATE_TOKEN = os.environ.get("REPLICATE_API_TOKEN")

Choices      = []
refinePrompt = ""
quality      = "speed"
imageNumber  = -1

def abs_path(filename):
    return os.path.join(BASE_DIR, filename)

def generate_image(prompt):
    headers = {
        "Authorization": f"Token {REPLICATE_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "version": "ac732df83cea7fff18b8472768c88ad041fa750ff7682a21affe81863cbe77e4",
        "input": {"prompt": prompt},
    }
    response = requests.post(
        "https://api.replicate.com/v1/predictions",
        headers=headers,
        json=payload,
    )
    prediction = response.json()
    prediction_url = prediction.get("urls", {}).get("get")
    if not prediction_url:
        return None
    for _ in range(60):
        result = requests.get(prediction_url, headers=headers).json()
        if result["status"] == "succeeded":
            return requests.get(result["output"][0]).content
        elif result["status"] == "failed":
            return None
        time.sleep(2)
    return None

@csrf_exempt
def admin_login(request):
    if request.method == "POST":
        data     = json.loads(request.body)
        username = data.get("username")
        password = data.get("password")
        user     = authenticate(request, username=username, password=password)
        if user and user.is_staff:
            login(request, user)
            return JsonResponse({"success": True})
        return JsonResponse({"success": False, "message": "Invalid credentials"}, status=401)
    return JsonResponse({"error": "POST only"}, status=405)

@csrf_exempt
def admin_logout(request):
    logout(request)
    return JsonResponse({"success": True})

def check_auth(request):
    return JsonResponse({
        "authenticated": request.user.is_authenticated and request.user.is_staff
    })

@csrf_exempt
def add_criminal(request):
    if request.method == "POST":
        try:
            full_name    = request.POST.get("full_name", "")
            age          = request.POST.get("age", None)
            gender       = request.POST.get("gender", "Unknown")
            case_details = request.POST.get("case_details", "")
            photo        = request.FILES.get("photo", None)
            criminal = Criminal(
                full_name=full_name,
                age=int(age) if age else None,
                gender=gender,
                case_details=case_details,
            )
            if photo:
                criminal.photo = photo
            criminal.save()
            return JsonResponse({"success": True, "id": criminal.id, "name": criminal.full_name})
        except Exception as e:
            return JsonResponse({"error": str(e)}, status=400)
    return JsonResponse({"error": "POST only"}, status=405)

def list_criminals(request):
    criminals = Criminal.objects.all().order_by("-added_on")
    data = []
    for c in criminals:
        data.append({
            "id":           c.id,
            "full_name":    c.full_name,
            "age":          c.age,
            "gender":       c.gender,
            "case_details": c.case_details,
            "photo":        request.build_absolute_uri(c.photo.url) if c.photo else None,
            "added_on":     c.added_on.strftime("%d-%m-%Y"),
        })
    return JsonResponse({"criminals": data})

@csrf_exempt
def delete_criminal(request, criminal_id):
    if request.method == "DELETE":
        try:
            c = Criminal.objects.get(id=criminal_id)
            c.delete()
            return JsonResponse({"success": True})
        except Criminal.DoesNotExist:
            return JsonResponse({"error": "Not found"}, status=404)
    return JsonResponse({"error": "DELETE only"}, status=405)

@csrf_exempt
def receive_get_request(request):
    global Choices, refinePrompt
    if request.method != "GET":
        return HttpResponse(status=405)
    receivedPrompt = request.GET.get("prompt", "")
    if len(receivedPrompt) > 4 and receivedPrompt != "undefined":
        refinePrompt = receivedPrompt
    system_message = """You are a prompt generator for stable diffusion.
Extract facial features from the description and return a comma-separated list only.
Example: 30 year old woman, oval face, brown eyes, short black hair, portrait, photorealistic"""
    completion = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user",   "content": refinePrompt},
        ],
        temperature=0.7,
    )
    sd_prompt = completion.choices[0].message.content
    sd_prompt += ", photo, portrait, face, plain background, high quality, photorealistic"
    Choices = [c.strip() for c in sd_prompt.split(",") if c.strip()]
    for i in range(3):
        image_bytes = generate_image(sd_prompt)
        if image_bytes:
            out_path    = abs_path(f"output_{i}.png")
            backup_path = abs_path(f"output_backup_{i}.png")
            with open(out_path, "wb") as f:
                f.write(image_bytes)
            shutil.copyfile(out_path, backup_path)
    return HttpResponse("Images generated successfully", status=200)

def receive_first_get_request(request):
    return FileResponse(open(abs_path("output_0.png"), "rb"), content_type="image/png")

def receive_second_get_request(request):
    return FileResponse(open(abs_path("output_1.png"), "rb"), content_type="image/png")

def receive_third_get_request(request):
    return FileResponse(open(abs_path("output_2.png"), "rb"), content_type="image/png")

def receive_ref_get_request(request):
    return FileResponse(open(abs_path("ref.png"), "rb"), content_type="image/png")

def receive_choices_get_request(request):
    return JsonResponse({"choices": Choices[:10]})

@csrf_exempt
def receive_sliders_input_post_request(request):
    global refinePrompt, Choices
    if request.method == "POST":
        try:
            data         = json.loads(request.body)
            choices      = data.get("choices", [])
            refinePrompt = ",".join([c.get("choice", "") for c in choices])
            Choices      = [c.get("choice") for c in choices]
            return JsonResponse({"message": "Received successfully"}, status=200)
        except Exception as e:
            return JsonResponse({"error": str(e)}, status=400)
    return JsonResponse({"error": "POST only"}, status=405)

@csrf_exempt
def receive_image_num_get_request(request):
    global imageNumber
    if request.method == "GET":
        imageNumber = int(request.GET.get("imagenum", 0))
        return HttpResponse("OK", status=200)
    return JsonResponse({"error": "GET only"}, status=405)

@csrf_exempt
def receive_quality_get_request(request):
    global quality
    if request.method == "GET":
        quality = request.GET.get("quality", "speed")
        return HttpResponse("OK", status=200)
    return JsonResponse({"error": "GET only"}, status=405)

def promptSafeCheck(request):
    if request.method == "GET":
        prompt       = request.GET.get("prompt", "")
        unsafe_words = ["kill", "murder", "nude", "naked", "violence", "blood"]
        for word in unsafe_words:
            if word.lower() in prompt.lower():
                return JsonResponse({"message": "unsafe"}, status=200)
        return JsonResponse({"message": "safe"}, status=200)
    return JsonResponse({"error": "GET only"}, status=405)