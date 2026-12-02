import joblib
import streamlit as st

# load model and vectorizer
vector = joblib.load("vector.pkl")
model = joblib.load("knn_model.pkl")

# page configuration
st.set_page_config(
    page_title="Amazon Review Sentiment",
    page_icon="🛒",
    layout="centered"
)

# title
st.title("🛒 Amazon Fine Food Review Sentiment Analysis")

st.write(
    "Enter an Amazon food review below and the model will predict"
    "whether the review is positive or negative."
)

# Review input
review = st.text_area(
    "Enter your review:",
    placeholder="Example: The Food was amazing and very tasty, great!",
    height=150
)

# prediction button

if st.button("👆🏻 To Predict Sentiment"):

    if review.strip()=="":
        st.warning("Please enter a review")

    else:

        # convert text into TF-IDF
        review_vector = vector.transform([review])

        # prediction
        prediction = model.predict(review_vector)[0]

        # display result
        if prediction == 1:
            st.success("😊 Positive Review")

        else:
            st.error("😌 Negative Review")


