import streamlit as st
import torch
from torchvision import transforms
from PIL import Image

from model import CNN6

classes = (
    'plane', 'car', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    model = CNN6(input=3, output=10)
    model.load_state_dict(
        torch.load("cifar10_cnn.pth", map_location=device)
    )
    model.to(device)
    model.eval()
    return model


model = load_model()

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

st.set_page_config(page_title="CIFAR-10 Classifier", layout="centered")

st.title("🧠 CIFAR-10 Image Classifier")
st.write("Upload an image and let the model predict the class.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, dim=1)

    st.markdown("### ✅ Prediction")
    st.write(f"**Class:** {classes[pred.item()]}")
    st.write(f"**Confidence:** {confidence.item() * 100:.2f}%")