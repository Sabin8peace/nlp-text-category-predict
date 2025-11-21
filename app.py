import streamlit as st
import PyPDF2
import model_utils as m

st.title("PDF Text Extractor & Text Classifier")

# Text input
user_text = st.text_input("Write your text:")

# File Upload
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

extracted_text = ""

if uploaded_file is not None:
    pdf_reader = PyPDF2.PdfReader(uploaded_file)

    for page in pdf_reader.pages:
        extracted_text += page.extract_text() + "\n"

    st.subheader("Extracted Text:")
    st.text_area("PDF Content", extracted_text, height=300)

# Final text to classify
final_text = extracted_text if extracted_text else user_text

if final_text:
    st.write("You typed/extracted:")
    st.success(final_text)

# Predict button
if st.button("Predict Category"):
    result = m.predict_text(final_text)
    st.info(f"Predicted Category: {result}")
