from flask import Flask, request, render_template
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Train the model once when the server starts
df = pd.read_csv('shs_data_150.csv')
le = LabelEncoder()
df['Favorite_Subject_Encoded'] = le.fit_transform(df['Favorite_Subject'])

X = df[['Math_Grade', 'Science_Grade', 'English_Grade', 'TLE_Grade', 'Favorite_Subject_Encoded']]
y = df['Recommended_Strand']

model = DecisionTreeClassifier(random_state=42, max_depth=4)
model.fit(X, y)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    user_data = {} # This will hold the numbers to send back to the web page
    
    if request.method == 'POST':
        # Get data from the web form
        math = int(request.form['math'])
        science = int(request.form['science'])
        english = int(request.form['english'])
        tle = int(request.form['tle'])
        fav_subject = request.form['fav_subject']
        
        # Save it to our dictionary
        user_data = {
            'math': math,
            'science': science,
            'english': english,
            'tle': tle,
            'fav_subject': fav_subject
        }
        
        # Convert favorite subject to the correct number format
        fav_encoded = le.transform([fav_subject])[0]
        
        # Make Prediction
        student_data = [[math, science, english, tle, fav_encoded]]
        prediction = model.predict(student_data)[0]
        
    return render_template('index.html', prediction=prediction, user_data=user_data)

# Required for Vercel
if __name__ == '__main__':
    app.run(debug=True)