
import streamlit as st
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms
from pathlib import Path

from src.resnet_model import create_resnet_model
# Page configuration
st.set_page_config(
    page_title="Brain MRI Classification",
    page_icon="🧠",
    layout="centered"
)

# Application heading
st.title("🧠 Brain MRI Classification")
st.write(
   "Educational image classification using "
"ResNet18 Transfer Learning."
)

st.divider()

st.markdown("""
<style>
    .main {
        background-color: #f5f7fb;
    }

    .block-container {
        padding-top: 2rem;
        max-width: 900px;
    }

    h1 {
        color: #17365d;
        text-align: center;
    }

    .stButton > button {
        background-color: #2563eb;
        color: white;
        border-radius: 10px;
        width: 100%;
        height: 3em;
        font-weight: bold;
    }

    .stButton > button:hover {
        background-color: #1d4ed8;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# Device selection
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

# Load trained model
# Load trained ResNet18 model
@st.cache_resource
def load_model():

    checkpoint_path = Path("models/resnet18_best.pth")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = create_resnet_model(
        num_classes=len(class_names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model, class_names
   


# Image preprocessing
# Image preprocessing for ResNet18
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Upload MRI image
st.subheader("Upload an MRI Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded MRI image",
        width=350
    )

    if st.button("Classify Image"):

        with st.spinner("Processing image..."):

            try:
                model, class_names = load_model()

                image_tensor = transform(image)
                image_tensor = image_tensor.unsqueeze(0)
                image_tensor = image_tensor.to(device)

                with torch.no_grad():

                    outputs = model(image_tensor)

                    probabilities = F.softmax(
                        outputs,
                        dim=1
                    )

                    confidence, predicted = torch.max(
                        probabilities,
                        dim=1
                    )

                predicted_class = class_names[
                    predicted.item()
                ]

                confidence_value = confidence.item() * 100

                st.subheader("Classification Result")

                st.success(
                    f"Predicted image class: {predicted_class}"
                )

                st.metric(
                    "Model confidence",
                    f"{confidence_value:.2f}%"
                )

                
                st.subheader("Class Probability Distribution")

                probability_values = probabilities[0].cpu().tolist()

                for name, probability in zip(class_names, probability_values):
                    st.write(f"**{name}** — {probability * 100:.2f}%")
                    st.progress(float(probability))

                st.caption(
                    "This is a model probability score, "
                    "not a measure of medical certainty."
                )



                st.caption(
                    "This is a model probability score, "
                    "not a measure of medical certainty."
                )

            except Exception as error:

                st.error(
                    f"An error occurred: {error}"
                )

st.divider()

st.warning(
    "Educational demonstration only. This model is "
    "not clinically validated and must not be used "
    "for medical diagnosis or treatment decisions."
)

with st.expander("About the AI Model"):
    st.write("**Architecture:** ResNet18")
    st.write("**Technique:** Transfer Learning")
    st.write("**Classes:** Glioma, Meningioma, Normal, Pituitary")
    st.write("**Best validation accuracy:** 85.71%")
    st.write(
        "The model is an educational image-classification "
        "experiment and is not clinically validated."
    )


st.caption("Brain MRI Classification | Deep Learning Project")
