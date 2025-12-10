import google.generativeai as genai
from PIL import Image

# Replace "YOUR_API_KEY" with the key you generated
genai.configure(api_key="AIzaSyDMpFc4hm1g1HjlPVz4CHnr4G9gDtnZ2_c")
# Load the image from your file system
img = Image.open("/home/kasi/Pictures/Screenshots/Screenshot from 2025-10-27 20-41-28.png")
for m in genai.list_models():
  # The 'generateContent' method is used for multimodal (text/image) requests
  if 'generateContent' in m.supported_generation_methods:
    print(f"- {m.name}")
#Create a clear, direct prompt for the model
prompt_text = "Look at the gripper in this image. has the gripper successfully pick the object? Please answer with 'True' or 'False'."
# This sets up an instance of the Gemini Pro Vision model [[2]]
model = genai.GenerativeModel('gemini-pro-latest') #gemini-flash-lite-latest

# Send the image and prompt to the model
response = model.generate_content([prompt_text, img])

# Print the model's text response
if response.text:
    print("Gemini Response:")
    print(response.text)