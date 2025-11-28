from flask import Flask, request, jsonify, render_template 
import pickle
import numpy as np
import pandas as pd

application = Flask(__name__)
app=application

# application starts
# import ridge regressor 
ridge_model = pickle.load(open('models/ridge.pkl', 'rb'))
scaler = pickle.load(open('models/scaler.pkl','rb'))

# home page
@app.route('/')
def index():
    return render_template('home.html') #goes to index.html -> finds inside templates folder



# prediction with respect to model
@app.route('/predictdata', methods=['GET','POST'])
def predict_data():
    if request.method=='POST':
        Temp = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Classes = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))

        input= [[Temp,RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]]
        new_data_scaled = scaler.transform(input) #-> to standardize the data
        result = ridge_model.predict(new_data_scaled)[0]

        return render_template('home.html', result=result) #since the result of HTML will be a list
    else:
        return render_template('home.html')


if __name__ == "__main__":
    app.run(host="0.0.0.0",debug=True) # this maps to the local IP address
    # default: runs on port 5000