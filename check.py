import os

import ee
from dotenv import load_dotenv

load_dotenv()
project = os.getenv("EARTH_ENGINE_PROJECT")
if not project:
    raise ValueError("EARTH_ENGINE_PROJECT is not set. Add it to your .env file.")

ee.Initialize(project=project)

print("Connected!")

collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")

print("Images:", collection.size().getInfo())