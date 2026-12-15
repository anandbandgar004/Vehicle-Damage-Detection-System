import pandas as pd
from jinja2 import Template
from html2image import Html2Image
from pathlib import Path
import shutil

BASE_DIR = Path(__file__).resolve().parent

# Load dataset
df = pd.read_excel(BASE_DIR / "indian_rc_dataset.xlsx")

# OPTIONAL: test first
# df = df.head(10)

# Load HTML template
with open(BASE_DIR / "rc_template.html", encoding="utf-8") as f:
    template = Template(f.read())

# Create output folder
output_folder = BASE_DIR / "rc_images"
output_folder.mkdir(exist_ok=True)

# Initialize html2image
hti = Html2Image(size=(600, 400))

for i, row in df.iterrows():
    html_content = template.render(
        vehicle_number=row['vehicle_number'],
        owner_name=row['owner_name'],
        brand=row['brand'],
        model=row['model'],
        color=row['color'],
        chassis_number=row['chassis_number']
    )

    try:
        file_name = f"rc_{i}.png"

        # Step 1: Save in current folder
        hti.screenshot(html_str=html_content, save_as=file_name)

        # Step 2: Move to rc_images folder
        shutil.move(file_name, output_folder / file_name)

        if i % 50 == 0:
            print(f"Generated {i} images...")

    except Exception as e:
        print(f"Error at {i}: {e}")

print("All images generated successfully!")