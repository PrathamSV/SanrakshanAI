import ee

ee.Initialize(project="harm-assessment-system")

print("Connected!")

collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")

print("Images:", collection.size().getInfo())