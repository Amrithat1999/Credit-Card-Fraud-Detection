from flask import Flask, render_template, request
import numpy as np
import pickle



app = Flask(__name__)

# Load the model from disk
model_filename = 'rfmodel (1).pkl'
with open(model_filename, 'rb') as model_file:
    clf = pickle.load(model_file)

@app.route('/')
def home():
    """Render home.html template for the home page."""
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle POST request to predict based on form input."""
    if request.method == 'POST':
        # Get the input message from the form
        user_input = request.form['message']

        # Check if the input is empty or contains only spaces
        if not user_input.strip():
            return render_template('home.html', error_message='Please enter your details')

        # Split the input and convert it to float values
        message = [float(x) for x in user_input.split()]

        # Reshape the data to match the model input shape
        vect = np.array(message).reshape(1, -1)

        # Make prediction using the loaded model
        my_prediction = clf.predict(vect)
        return render_template('result.html', prediction=my_prediction)
    return "No file uploaded."
if __name__ == '__main__':
    app.run(debug=True)
