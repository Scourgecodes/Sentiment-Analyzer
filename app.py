import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Simple Dataset to train our AI
training_reviews = [
    "I loved this gaming walkthrough, amazing gameplay!", "Awesome video, keep it up!",
    "Great graphics and excellent commentary.", "This is the best channel ever.",
    "This video is terrible and boring.", "Worst gameplay I have ever seen.",
    "Waste of time, the audio quality is bad.", "I hate this game, poorly played.",
    "It was an okay video.", "Just a normal walkthrough.", "Fine, nothing special."
]
# Labels: 1 = Positive, 0 = Negative, 2 = Neutral
training_labels = [1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 2]

# 2. Train the Model
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(training_reviews)

model = LogisticRegression()
model.fit(X_train, training_labels)

# 3. Streamlit Web Interface Layout
st.title("🎮 Scourge Channel - Sentiment Analyzer")
st.write("Paste a comment from your YouTube channel below to see if it's Positive, Negative, or Neutral!")

user_input = st.text_area("Enter YouTube Comment:", "")

if st.button("Analyze Sentiment"):
    if user_input.strip() != "":
        # Transform and Predict
        processed_input = vectorizer.transform([user_input])
        prediction = model.predict(processed_input)[0]
        
        # Display Results
        if prediction == 1:
            st.success("Result: Positive! ✨ Your viewers love it!")
        elif prediction == 0:
            st.error("Result: Negative! 💔 Time to check for constructive feedback.")
        else:
            st.warning("Result: Neutral. 😐 Just a standard comment.")
    else:
        st.info("Please type something first, my love!")