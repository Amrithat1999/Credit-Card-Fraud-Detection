# app.py
from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load the saved ensemble model from the file
with open("random_f_model.pkl", 'rb') as model_file:
    rfm = pickle.load(model_file)

with open('decision_t_model.pkl', 'rb') as model_file:
    dtm = pickle.load(model_file)

with open('svclass_model.pkl', 'rb') as model_file:
    svm = pickle.load(model_file)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        Is_declined_data = int(request.form['Is_declined'])
        isForeignTransaction_data = int(request.form['isForeignTransaction'])
        isHighRiskCountry_data = int(request.form['isHighRiskCountry'])

        merchant_id = int(request.form['merchant_id'])
        avg_amt = float(request.form['avg_amt'])
        transection_amt = float(request.form['transection_amt'])
        total_declines = int(request.form['total_declines'])
        Daily_chargeback_avg_amt = float(request.form['Daily_chargeback_avg_amt'])
        avg_chbk_amt_6month = float(request.form['avg_chbk_amt_6month'])
        chbk_freq_6month = request.form['chbk_freq_6month']

        input_data = pd.DataFrame([[merchant_id, avg_amt, transection_amt, total_declines,
                                    Daily_chargeback_avg_amt, avg_chbk_amt_6month, chbk_freq_6month,
                                    Is_declined_data, isForeignTransaction_data, isHighRiskCountry_data]],
                                    columns=['Merchant_id', 'Average Amount/transaction/day',
                                             'Transaction_amount', 'Is declined',
                                             'Total Number of declines/day', 'isForeignTransaction',
                                             'isHighRiskCountry', 'Daily_chargeback_avg_amt',
                                             '6_month_avg_chbk_amt', '6-month_chbk_freq'])
        print(input_data)
        # Make predictions using the loaded models
        prediction_rfm = rfm.predict(input_data)
        print('prediction_rfm',prediction_rfm)
        prediction_dtm = dtm.predict(input_data)
        print('prediction_dtm',prediction_dtm)

        # prediction_svm = svm.predict(input_data)
        # print('prediction_svm',prediction_svm)

        # predictions = [prediction_rfm, prediction_dtm]#, prediction_svm]
        # print('predictions',predictions)
        # final_prediction = max(set(predictions), key=predictions.count)
        data=[]
        data.extend([int(prediction_rfm),int(prediction_dtm)])
        
        print(data)
        zero=0
        one=0
  

        one, zero = sum(1 for i in data if i == 1), sum(1 for i in data if i == 0)
        final_prediction = 0 if zero > one else 1

        print("Prediction:", final_prediction)


        return render_template('result.html', prediction_text=final_prediction)

if __name__ == "__main__":
    app.run(debug=True)
