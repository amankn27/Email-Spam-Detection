import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st

Data = pd.read_csv("spam.csv")
#print(Data.head(5))
Data.drop_duplicates(inplace=True)
Data['Category'] = Data['Category'].replace(['ham','Spam'],['not spam','spam'])

mess1 = Data['Message']
cate = Data['Category']

(mess1_train,mess1_test,cate_train,cate_test) = train_test_split(mess1 , cate, test_size=0.2) 

cv = CountVectorizer(stop_words='english')
feature = cv.fit_transform(mess1_train)

#model
model = MultinomialNB()
model.fit(feature, cate_train)

#test
feature_test = cv.transform(mess1_test)
print(model.score(feature_test, cate_test))

#Result
def predict(message):
 input_message = cv.transform([message]).toarray()
 result = model.predict(input_message)
 return result 
   
#Predict
output = predict('Congratulation, you have won the lottery')
print(output)

st.title("Email Spam Detection")

input_message = st.text_input("Enter your message")

if st.button("Validate"):
    output = predict(input_message)

    if output == 'spam':
        st.error(output)
    else:
        st.success(output)
