import streamlit as st
import PyPDF2
import trainsbn as t
st.title("PDF Text Extractor")
extracted_text = st.text_input("Write Your Text")

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    # Read PDF
    pdf_reader = PyPDF2.PdfReader(uploaded_file)

    extracted_text = ""
    for page in pdf_reader.pages:
        extracted_text += page.extract_text() + "\n"

    # Show the text
    st.subheader("Extracted Text:")
    st.text_area("PDF Content", extracted_text, height=400)
if extracted_text:
    st.write("You typed:", extracted_text)

btn = st.button("Predict Context")
if btn:
    result = t.predict_text(extracted_text)
    prediction = result
    st.info(prediction)
