import os, io
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from PIL import Image, ImageOps

load_dotenv(".env")
img = ImageOps.exif_transpose(Image.open("test_car.jpeg")).convert("RGB")
buf = io.BytesIO()
img.save(buf, "JPEG")

client = InferenceClient(provider="fal-ai", api_key=os.environ["HF_TOKEN"])
out = client.image_to_image(
    buf.getvalue(),
    prompt=("Repair all scratches and dents, remove mud and dirt, and restore the paint "
            "to a clean glossy factory finish. Keep the exact same car, model, colour, "
            "wheels, badges, camera angle and framing."),
    model="Qwen/Qwen-Image-Edit",
)
out.save("hf_test.jpg")
print("saved hf_test.jpg")