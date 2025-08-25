import streamlit as st
import torch
from torchvision import transforms, models
from PIL import Image

# Charger le modèle EfficientNet
@st.cache_resource
def load_model():
    try:
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 1)  # Classification binaire

        # Charger les poids du modèle
        try:
            model.load_state_dict(torch.load("efficientnet_model.pth", map_location=torch.device('cpu')))
        except FileNotFoundError:
            st.error("❌ Le fichier 'efficientnet_model.pth' est introuvable. Vérifiez son emplacement.")
            return None
        except Exception as e:
            st.error(f"❌ Erreur lors du chargement du modèle : {e}")
            return None

        model.eval()
        return model
    except Exception as e:
        st.error(f"❌ Erreur inattendue lors de la configuration du modèle : {e}")
        return None

# Charger le modèle
model = load_model()

if model is None:
    st.stop()  # Stop l'application si le modèle n'est pas chargé

# Définir les transformations d'image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Interface utilisateur Streamlit avec un design amélioré
st.markdown("""
    <style>
    .main-title {
        font-size: 36px;
        font-weight: bold;
        color: #2C3E50;
        text-align: center;
        margin-bottom: 20px;
    }
    .sub-title {
        font-size: 18px;
        color: #7F8C8D;
        text-align: center;
        margin-bottom: 40px;
    }
    .confidence {
        font-size: 18px;
        font-weight: bold;
        color: #27AE60;
    }
    .error {
        font-size: 16px;
        color: #E74C3C;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-title'>Détection de Cancer de la Peau avec EfficientNet</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Chargez une image ou prenez une photo pour la classifier en bénin ou malin.</div>", unsafe_allow_html=True)

# Conteneur principal pour l'application
with st.container():
    # Disposition en colonnes pour améliorer l'esthétique
    col1, col2 = st.columns(2)

    with col1:
        uploaded_file = st.file_uploader("📎 Choisissez une image...", type=["jpg", "jpeg", "png"])

    with col2:
        camera_image = st.camera_input("📷 Prenez une photo")

    # Affichage de l'image et prédiction
    if uploaded_file is not None or camera_image is not None:
        try:
            # Charger et afficher l'image
            image = Image.open(uploaded_file or camera_image).convert("RGB")
            st.image(image, caption="Image chargée", use_column_width=True)

            st.write("🔄 **Classification en cours...**")

            # Prétraitement
            input_tensor = transform(image).unsqueeze(0)

            # Prédiction
            with torch.no_grad():
                output = model(input_tensor)
                prediction = torch.sigmoid(output).item()

            # Résultat
            if prediction > 0.5:
                st.success("🟥 **Résultat : Malin (Positif)**")
                st.markdown(f"<div class='confidence'>Score de confiance : {prediction:.2f}</div>", unsafe_allow_html=True)
            else:
                st.success("🟩 **Résultat : Bénin (Négatif)**")
                st.markdown(f"<div class='confidence'>Score de confiance : {prediction:.2f}</div>", unsafe_allow_html=True)

        except Exception as e:
            st.markdown(f"<div class='error'>❌ Erreur lors du traitement de l'image : {e}</div>", unsafe_allow_html=True)

# Pied de page
st.markdown("""
    <hr style="margin-top: 40px;">
    <div style="text-align: center; color: #BDC3C7;">
        &copy; 2024 - Application de détection de cancer de la peau basée sur EfficientNet
    </div>
""", unsafe_allow_html=True)
