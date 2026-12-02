import os
from PIL import Image, ImageEnhance

os.makedirs("data/input", exist_ok=True)
os.makedirs("data/output", exist_ok=True)

img = Image.open("data/Lena.png").convert("RGB")
img = img.resize((512, 384))

for i in range(100):
    new_img = img.copy()

    if i % 2 == 1:
        new_img = new_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    brightness = 0.8 + (i % 5) * 0.1
    new_img = ImageEnhance.Brightness(new_img).enhance(brightness)
    new_img.save(f"data/input/image_{i:03d}.ppm")

print("100 input images generated successfully!")
